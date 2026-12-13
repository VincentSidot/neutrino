#!/usr/bin/env python3
"""Offline SealKV 4-bit/3-bit QSA KV quantization simulator (#8).

Reads an F16 QSA Q/K/V dump from `NEUTRINO_DUMP_QSA_KV` (`long1`, 2112 sparse
tokens across all 10 backbone QSA layers) and evaluates exact attention-output
relative L2 error and attention-weight KL divergence across candidate schemes:
  - Q8_0 (current #7 baseline: 272 B/head)
  - Plain INT4 sym (Q4_0, blk=32: 144 B/head) & asym (Q4_1, blk=32: 160 B/head)
  - RHT(32) / RHT(256) + INT4 sym (144 B/head) & asym/BMS (160 B/head, blk=16: 192 B/head)
  - Sink-calibrated K channel-mean subtraction (BMS_K) + RHT + INT4/INT3
  - + 16-token F16 sink (`pos < 16`, 0.31 MiB total VRAM across 10 layers)

Usage:
  python3 tools/sealkv_sim.py /path/to/qwen4_long1_qsa_kv.bin
"""

from __future__ import annotations

import math
import struct
import sys
from typing import Dict, List, Tuple

import numpy as np

MAGIC = 0x5345414C  # "SEAL"


def fwht_matrix(n: int) -> np.ndarray:
    """Normalized Walsh-Hadamard matrix H_n (orthogonal: H @ H.T = I)."""
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(n)).astype(np.float32)


def make_rht_signs(dim: int, seed: int = 0x5E41_4B56) -> np.ndarray:
    """Deterministic +/-1 diagonal signs (reproducible in Zig via simple hash)."""
    signs = np.empty(dim, dtype=np.float32)
    x = seed & 0xFFFFFFFF
    for i in range(dim):
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        signs[i] = 1.0 if ((x >> 31) == 0) else -1.0
    return signs


def apply_rht(x: np.ndarray, h_blk: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Applies blockwise RHT `H_b @ diag(signs)` along the last axis."""
    orig_shape = x.shape
    dim = orig_shape[-1]
    b = h_blk.shape[0]
    xs = (x * signs).reshape(-1, dim // b, b)
    out = np.einsum("...j,ij->...i", xs, h_blk)
    return out.reshape(orig_shape)


def quant_sym(x: np.ndarray, bits: int, blk: int) -> np.ndarray:
    """Symmetric per-subblock quantization with f16 scale."""
    qmax = (1 << (bits - 1)) - 1  # 7 for 4-bit, 3 for 3-bit, 127 for 8-bit
    orig_shape = x.shape
    xb = x.reshape(-1, blk)
    amax = np.max(np.abs(xb), axis=-1, keepdims=True)
    scale_f16 = (amax / float(qmax)).astype(np.float16)
    scale = scale_f16.astype(np.float32)
    inv_s = np.where(scale > 0.0, 1.0 / scale, 0.0)
    q = np.clip(np.rint(xb * inv_s), -qmax, qmax)
    return (q * scale).reshape(orig_shape)


def quant_asym(x: np.ndarray, bits: int, blk: int) -> np.ndarray:
    """Asymmetric (BMS / Q4_1-style min+scale) per-subblock quantization with f16 params."""
    qmax = (1 << bits) - 1  # 15 for 4-bit, 7 for 3-bit
    orig_shape = x.shape
    xb = x.reshape(-1, blk)
    xmin = np.min(xb, axis=-1, keepdims=True).astype(np.float16).astype(np.float32)
    xmax = np.max(xb, axis=-1, keepdims=True)
    span = np.maximum(xmax - xmin, 0.0)
    scale = (span / float(qmax)).astype(np.float16).astype(np.float32)
    inv_s = np.where(scale > 0.0, 1.0 / scale, 0.0)
    q = np.clip(np.rint((xb - xmin) * inv_s), 0.0, float(qmax))
    return (q * scale + xmin).reshape(orig_shape)


def quant_bms_sym(x: np.ndarray, bits: int, blk: int) -> np.ndarray:
    """Block-Mean Subtraction (mean + symmetric scale in f16) per subblock."""
    qmax = (1 << (bits - 1)) - 1  # 7 for 4-bit, 3 for 3-bit
    orig_shape = x.shape
    xb = x.reshape(-1, blk)
    mean = np.mean(xb, axis=-1, keepdims=True).astype(np.float16).astype(np.float32)
    xc = xb - mean
    amax = np.max(np.abs(xc), axis=-1, keepdims=True)
    scale = (amax / float(qmax)).astype(np.float16).astype(np.float32)
    inv_s = np.where(scale > 0.0, 1.0 / scale, 0.0)
    q = np.clip(np.rint(xc * inv_s), -qmax, qmax)
    return (q * scale + mean).reshape(orig_shape)


def load_dump(path: str) -> Tuple[dict, List[dict]]:
    with open(path, "rb") as f:
        hdr = struct.unpack("<8I", f.read(32))
        magic, ver, n_layers, seq_len, n_head, n_kv, hd, max_sel = hdr
        if magic != MAGIC or ver != 1:
            raise ValueError(f"bad magic {magic:#x} ver {ver}")
        layers = []
        for _ in range(n_layers):
            n_sel = struct.unpack("<I", f.read(4))[0]
            sel = np.frombuffer(f.read(max_sel * 4), dtype=np.uint32).copy()[:n_sel]
            q = np.frombuffer(f.read(n_head * hd * 4), dtype=np.float32).copy().reshape(n_head, hd)
            kv = np.frombuffer(f.read(seq_len * 2 * n_kv * hd * 2), dtype=np.float16).copy()
            kv = kv.reshape(seq_len, 2, n_kv, hd)
            layers.append({"n_sel": n_sel, "sel": sel, "q": q, "k": kv[:, 0], "v": kv[:, 1]})
    meta = {
        "n_layers": n_layers,
        "seq_len": seq_len,
        "n_head": n_head,
        "n_kv": n_kv,
        "hd": hd,
        "max_sel": max_sel,
    }
    return meta, layers


def attn_ref(q: np.ndarray, k_sel: np.ndarray, v_sel: np.ndarray, scale: float) -> Tuple[np.ndarray, np.ndarray]:
    """Exact GQA 8:1 attention -> (weights [16, n_sel], out [16, 256])."""
    n_head, hd = q.shape
    n_kv = k_sel.shape[1]
    gqa = n_head // n_kv
    w_all = np.empty((n_head, k_sel.shape[0]), dtype=np.float32)
    o_all = np.empty((n_head, hd), dtype=np.float32)
    for kvh in range(n_kv):
        qh = q[kvh * gqa : (kvh + 1) * gqa]  # [8, 256]
        kh = k_sel[:, kvh, :]  # [n_sel, 256]
        vh = v_sel[:, kvh, :]  # [n_sel, 256]
        scores = (qh @ kh.T) * scale  # [8, n_sel]
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        w_all[kvh * gqa : (kvh + 1) * gqa] = probs
        o_all[kvh * gqa : (kvh + 1) * gqa] = probs @ vh
    return w_all, o_all


def eval_scheme(
    layers: List[dict],
    hd: int,
    *,
    name: str,
    bytes_per_head: int,
    bits: int,
    mode: str,
    blk: int,
    rht_blk: int,
    sink_toks: int,
    k_ch_mean: bool,
) -> dict:
    scale = 1.0 / math.sqrt(float(hd))
    signs = make_rht_signs(hd)
    h_mat = fwht_matrix(rht_blk) if rht_blk > 0 else None

    rel_l2_all = []
    attn_kl_all = []
    max_rel_l2 = 0.0
    max_kl = 0.0

    for lyr in layers:
        sel = lyr["sel"]
        q = lyr["q"]
        k_full = lyr["k"].astype(np.float32)  # [seq, n_kv, hd]
        v_full = lyr["v"].astype(np.float32)
        k_sel_ref = k_full[sel]
        v_sel_ref = v_full[sel]
        w_ref, o_ref = attn_ref(q, k_sel_ref, v_sel_ref, scale)

        # Optional per-head channel-mean subtraction on K (calibrated on first 16 tokens;
        # shift-invariant under softmax so zero bias correction needed at read time!).
        if k_ch_mean:
            mu_k = np.mean(k_full[: max(16, sink_toks)], axis=0, keepdims=True)  # [1, n_kv, hd]
            k_work = k_sel_ref - mu_k
        else:
            k_work = k_sel_ref

        if rht_blk > 0:
            q_rot = apply_rht(q, h_mat, signs)
            k_rot = apply_rht(k_work, h_mat, signs)
            v_rot = apply_rht(v_sel_ref, h_mat, signs)
        else:
            q_rot = q
            k_rot = k_work
            v_rot = v_sel_ref

        def qfn(arr: np.ndarray) -> np.ndarray:
            if mode == "sym":
                return quant_sym(arr, bits, blk)
            if mode == "asym":
                return quant_asym(arr, bits, blk)
            if mode == "bms_sym":
                return quant_bms_sym(arr, bits, blk)
            raise ValueError(mode)

        k_q = qfn(k_rot)
        v_q = qfn(v_rot)

        if sink_toks > 0:
            sink_mask = sel < sink_toks
            k_q[sink_mask] = k_rot[sink_mask].astype(np.float16).astype(np.float32)
            v_q[sink_mask] = v_rot[sink_mask].astype(np.float16).astype(np.float32)

        w_got, o_got_rot = attn_ref(q_rot, k_q, v_q, scale)
        if rht_blk > 0:
            # Inverse RHT: (H D)^-1 = D H^T = D H.
            o_got = apply_rht(o_got_rot, h_mat, np.ones_like(signs)) * signs
        else:
            o_got = o_got_rot

        # Metrics across 16 heads
        for h in range(q.shape[0]):
            denom = float(np.linalg.norm(o_ref[h])) + 1e-12
            rel = float(np.linalg.norm(o_got[h] - o_ref[h])) / denom
            rel_l2_all.append(rel)
            if rel > max_rel_l2:
                max_rel_l2 = rel
            p = np.clip(w_ref[h], 1e-12, 1.0)
            q_p = np.clip(w_got[h], 1e-12, 1.0)
            kl = float(np.sum(p * np.log(p / q_p)))
            attn_kl_all.append(kl)
            if kl > max_kl:
                max_kl = kl

    return {
        "name": name,
        "bph": bytes_per_head,
        "ratio_f16": 512.0 / bytes_per_head,
        "mean_l2": float(np.mean(rel_l2_all)),
        "max_l2": max_rel_l2,
        "mean_kl": float(np.mean(attn_kl_all)),
        "max_kl": max_kl,
    }


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <qsa_kv_dump.bin>", file=sys.stderr)
        return 2
    meta, layers = load_dump(sys.argv[1])
    print(
        f"Loaded QSA F16 dump: {meta['n_layers']} layers, seq_len={meta['seq_len']}, "
        f"n_head={meta['n_head']}, n_kv={meta['n_kv']}, hd={meta['hd']}"
    )

    # Check K/V outlier stats first (sink vs non-sink)
    k0 = np.stack([l["k"].astype(np.float32) for l in layers], axis=0)
    v0 = np.stack([l["v"].astype(np.float32) for l in layers], axis=0)
    print(
        f"K max|x|: sink[0..15]={np.max(np.abs(k0[:, :16])):.2f}, "
        f"rest[16..]={np.max(np.abs(k0[:, 16:])):.2f} | "
        f"V max|x|: sink={np.max(np.abs(v0[:, :16])):.2f}, rest={np.max(np.abs(v0[:, 16:])):.2f}"
    )
    print(
        f"K channel-mean RMS: {np.sqrt(np.mean(np.mean(k0[:, 16:], axis=1) ** 2)):.3f} "
        f"vs std: {np.sqrt(np.mean(np.std(k0[:, 16:], axis=1) ** 2)):.3f}\n"
    )

    configs = [
        ("Q8_0 (baseline #7)", 272, 8, "sym", 32, 0, 0, False),
        ("Plain Q4_0 (sym blk32)", 144, 4, "sym", 32, 0, 0, False),
        ("Plain Q4_1 (asym blk32)", 160, 4, "asym", 32, 0, 0, False),
        ("Plain Q4_1 + Sink16", 160, 4, "asym", 32, 0, 16, False),
        ("RHT32 + Q4_0 (sym blk32)", 144, 4, "sym", 32, 32, 0, False),
        ("RHT32 + Q4_0 + Sink16", 144, 4, "sym", 32, 32, 16, False),
        ("RHT32 + Q4_1 (asym blk32) + Sink16", 160, 4, "asym", 32, 32, 16, False),
        ("RHT256 + Q4_0 (sym blk32)", 144, 4, "sym", 32, 256, 0, False),
        ("RHT256 + Q4_0 + Sink16", 144, 4, "sym", 32, 256, 16, False),
        ("RHT256 + Q4_1 (asym blk32)", 160, 4, "asym", 32, 256, 0, False),
        ("RHT256 + Q4_1 (asym blk32) + Sink16", 160, 4, "asym", 32, 256, 16, False),
        ("RHT256 + BMS_sym(blk32) + Sink16", 160, 4, "bms_sym", 32, 256, 16, False),
        ("RHT256 + Q4_1 (asym blk16) + Sink16", 192, 4, "asym", 16, 256, 16, False),
        ("K_chMean + RHT256 + Q4_0 + Sink16", 144, 4, "sym", 32, 256, 16, True),
        ("K_chMean + RHT256 + Q4_1 + Sink16", 160, 4, "asym", 32, 256, 16, True),
        ("RHT256 + Q3_0 (sym blk32) + Sink16", 112, 3, "sym", 32, 256, 16, False),
        ("RHT256 + Q3_1 (asym blk32) + Sink16", 128, 3, "asym", 32, 256, 16, False),
    ]

    print(
        f"{'Scheme':<36} {'B/hd':>5} {'vsF16':>6} {'Mean RelL2':>11} {'Max RelL2':>10} {'Mean AttnKL':>12} {'Max AttnKL':>11}"
    )
    print("-" * 97)
    for name, bph, bits, mode, blk, rht_blk, sink, k_mu in configs:
        res = eval_scheme(
            layers,
            meta["hd"],
            name=name,
            bytes_per_head=bph,
            bits=bits,
            mode=mode,
            blk=blk,
            rht_blk=rht_blk,
            sink_toks=sink,
            k_ch_mean=k_mu,
        )
        print(
            f"{res['name']:<36} {res['bph']:>5d} {res['ratio_f16']:>5.2f}x "
            f"{res['mean_l2']:>11.5f} {res['max_l2']:>10.5f} "
            f"{res['mean_kl']:>12.3e} {res['max_kl']:>11.3e}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
