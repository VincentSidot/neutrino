#!/usr/bin/env python3
"""Batched H100/A100 `NemoChonk-Nano-95B-A7B` -> `neutrino` native `g8i8` (`2.0625 bpw`) quantizer.

Streams 1 MoE layer at a time (28 layers x 512 experts = 14,336 experts, 90.19B params -> 21.66 GiB):
  - Embedded bit-exact `Gauss8D-i8-63` LUT (`SHA-256 = ec7e5884...`) matching `src/quant/g8i8.zig`.
  - Exact `sealkv.zig:signs` `RHT-256` (`768 = 3x256` for `w1`, `4096 = 16x256` for `w2`).
  - Exact Mistral ML5 `clamped_relu2(x, 16.0) = relu(bf16(16 * tanh(x / 16)))^2`.
  - Real multilingual calibration activations (`nemochonk-cal`) + `FEED` router-differencing + Layer Shrinkage.
  - Batched GPU `Block-LDLQ` + exact joint per-tile scale refit (`B = 16..32` experts in parallel).
  - Atomic per-layer checkpoint `blk.<LL>.g8i8.bin` + `blk.<LL>.done.json` streamed to Google Drive via `rclone`
    (`done.json` always uploaded LAST for preemption-safe auto-resume).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import struct
import subprocess
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

MOE_LAYERS = [5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34, 36, 39, 41, 43, 45, 48, 50, 52, 54, 57, 59, 61, 64, 66]
N_EXPERTS = 512
LATENT_DIM = 768
HIDDEN_DIM = 4096
TOP_K = 10

EXPECTED_LUT_SHA256 = "ec7e5884434d5327e91a5ebafe3344040da95401ebfb40ea68dce01308040845"
# Exact 256 x 8 u8 magnitudes [6..63] matching `src/quant/g8i8.zig:codebook_v2` bit-for-bit!
_G8I8_LUT_B64 = (
    "CRgZDh0WCQc0DgwOIwwKDA4pDx8pDQwLJyALDg0LHhwXCRQGCAgUCgkNBwszCAkLCg8QHygNEywIFBYUBwgICAsMHQwcDBwe"
    "CQcHIRoICQgUExcqDzAPDQsKCAkpChsJCQgJGgkKJwoIBwkHFBMHByQRKBENIg4KCwscHBscHQsJCgoMDh4MMRYICRgJCRQY"
    "DQsdDDYKGxAqCQoICQgJCQkSBwgJCSUIMAsKCwseCgwLDwwSCwk7DAwKBxcWBhgICAgbCAgWBwcdCgkICwkcHCAMIyMKCwwL"
    "JRIMChAgIQsIEwkHBwkVFh0LCQksCQoKDx4KCggeGxgNGjsWDhAODBYHCAcHCAcHCgoJCyMJJCEiCQwgCR4VCQw+DQwKDw0O"
    "HwwODioOKgwJCAkICCIKGgkhJQshCQwPExcMBgcLBwYbJwkKEBMIGQoLCgsKCx0tBwkiCRoICAgJGhcJBxoTBx8KGQcJFwgI"
    "EwgWFwgdCAgLCgovDB4LCSMLCyIKDAsnGAkJFBgYGgkLCAkaJQoJGgkIFgkIGBcXCwgcCBgICBwOCy8PIwsKHQgHCAYRBwcU"
    "IgwkDAoMIwwbEBsaCiIMIAsaCR0JCBsHCAkTFxYHCBQNIA0LJi0OCwsZCR8dHwwICQgJCwkmGAoJCQoJGgorCgorCgoLHAoI"
    "CygYCgsNHiEKDAsLDiQmIxwJCBAIGggWBxMUBxEHCAoKGBkZBxgIERIJEgkHBwkeHB8RCwkNJAkRFAsiDCAqDRgUBxgbCAgK"
    "CB8fDAoKCR8VCB4KCAgHCBsLKBcnDAoJDg0KEgo0CyMeIAoKHwkZCSIKDAsMMQsMHhwKGwobCgoMIx4eDAwhCw0HBxYHFQgH"
    "BwkZBxoZCxMXGAkJCAgMKQcWBwgHFwgIBxkJCwgYCyIICBYICAgjCQwiCQskCQkbChcHBxsHBwgJHwcSCAkeGwoHCBgRCQol"
    "CwkqGgkICgoJBzQICgoKCgkLGQoQJwkJCgsICQkxCAkHCAcGFQgWBwgjBggICAgHCAoGFAcVGBAhFwgIFAgHCRkHExUTCAcJ"
    "KAgIChkLGAsKBgcKBgYWCRYYGgkWCgsICBcoCAkKCAkJBwgHBx4HByAJCiAkDgwJDQ4MDg01IgwICAodCBoIGwkKCwoJGygJ"
    "DB8LCyIeECAKHQwTIQsqDQkJBwsXGAcZHhsLCR8bCgoKDCMMDwwyDAwJDQshKwsfDA0cDQ07DQ0GGgcXBwkIDAcGCgofBwcH"
    "CR8KCgsrChQKCCcJCAsZCgkICSUICxcJJQsNCyUjDhYMDDIMCQsLIQgYCRsHCQkiIQoMCwkfHB4GCAkHCRUWBhsrCgsKCQoI"
    "FRYhDQgIChQIGA0bGBUIGwsdCi0MCgoKIh4cCyULCxYbGQcJCAkWCREPDQsOIDcKMg0LDQkMHwoMKgoMEAsMMRwZDAgICAgW"
    "GgcHCAkJIAcjDww0EBANDQoqEh8NJg0LBwcbCAcHCBQKDh4oHAoNCSAHCBYICQoJCBoMGRgICAcJChUZKQkMCAgIDBkWGQgI"
    "CR0KCBUIGAkJCBciCAoJCQcHCBQKBwgGDBENMgsLKAwJGQkeGAkWFQsJCQcXGRoXCgkJCSgZCQoMCgoJCQgIMzInCw4NDAsN"
    "FhoLCAkkCQkYCxYOGQgfCx0NHyIbDA0cIAwNCyMNCywKHwkYChkaCQsJEiEoJAoRDQwtCh8MHwoPDCAKKx8MCgkOFwkrCggY"
    "DCUlCQ0hCw4IBgoKEQcYGAoJCAkICiYZDA4sFw0QISMLCi8LGiALCicJHAoaCxAJBwoHJQcJBwkLESULDCUjDxQyIw4PCwwL"
    "IyoQDQwqEAwfGRAaCQgJCAwJJCMMCyMKGQoICAwZCSQODw8eCw4OOSIIGwsJCQoXCwwNCykjIw0XChYXCAoWCBoKCR0YGwkX"
    "CwwmKAsdCwsKLQocCwoKChkJCSYKCggKBwYXEREKEwcyDQwgCwsNDhIUBhQICAgJDAsqCwciCwwJKgwJCgkLGhcKBwgIGRYJ"
    "Cw4hLwwMCx4PGgoHGAobGwsLCyIMCiIjGgcKChcbCAgIBw0JBhMHEhoJHggQGgsaIAwxCg0KCwsMKw8nDQsPIxwdChwLCQoc"
    "CA4XGQkIGhQICAgWBwcIFSYdHgkJDAwICgkMIgsgGh0JGR0KCQgaCgoJCS0NCgsfCwwQOwsKDQoNHgssDh8PHSkNFxAWDicf"
    "IAsKIQsKIQseKg4pDwwTCwcHFQgHBwkGCBULCBUICSIKCAkIIw0LKDkLHQwLDAwODA4KMicMCw8HCgYGBwcGCAsXFAcLGAcU"
    "GSAQDAwhDC0IGQcJGBkJChIQDBI/EwwQCQgjFxQUCA0HFgkJBgkUBgseCggUHh8JBw0YBxwLGwghCRgNCwsSLgoQHgsXDAw0"
    "CwkJHgwuDAsRNQoOFAweDgcKBxYcFxgLGQgGCAgJCRcNEw4NDg01JBoJCgkbCgkYCAoZGAcZGQgeDwcIBxYHCBUIGQcgCQkJ"
    "CwkJCh0qDQgJCRoICBMHJBYIBwcXCA0HDCYjChYPJgwLChwICAkcIQkYCAgICQYWCAsGCR8HChULLAsJHAoICQwiISILCwoL"
    "IQsKDQwLMgwLCgsnIQwjCy8MCgsLCwkiCiIMCi0NFAkVCBkHCxwbCAkMIg4NJQwlCCUZCQkJCQkHBwcHBgoKHyAhJAwODQ0i"
    "Gw8JGCIKGh0JJgsJCAspCggVBxsHHQgJCwkbGggKCSA="
)

_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
_RCLONE_FLAGS = ["--transfers", "4", "--checkers", "8", "--drive-chunk-size", "64M", "--fast-list"]


def load_g8i8_codebook(device: torch.device) -> torch.Tensor:
    raw = base64.b64decode(_G8I8_LUT_B64)
    sha = hashlib.sha256(raw).hexdigest()
    assert sha == EXPECTED_LUT_SHA256, f"LUT SHA mismatch: {sha}"
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(256, 8).copy()
    return torch.from_numpy(arr).to(device=device, dtype=torch.float32)


def make_sealkv_rht256_signs(dim: int, device: torch.device) -> torch.Tensor:
    assert dim % 256 == 0
    state = 0x5E41_4B56
    s256: list[float] = []
    for _ in range(256):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        s256.append(1.0 if (state >> 31) == 0 else -1.0)
    return torch.tensor(s256 * (dim // 256), device=device, dtype=torch.float32)


def fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    h = x
    step = 1
    while step < n:
        h = h.reshape(*x.shape[:-1], -1, 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.stack([a + b, a - b], dim=-2).reshape_as(x)
        step <<= 1
    return h * (1.0 / (n**0.5))


def block_rht(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    return fwht_last_dim((x.float() * signs).reshape(-1, 256)).reshape(orig)


def block_rht_inv(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    return fwht_last_dim(x.float().reshape(-1, 256)).reshape(orig) * signs


def rotate_hessian_rht_batch(h: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Exact `R H R^T` for batched `[B, K, K]` Hessians."""
    tmp = block_rht(h, signs)
    return block_rht(tmp.transpose(-1, -2).contiguous(), signs).transpose(-1, -2).contiguous()


def decode_mxfp4_batch(w_u8: torch.Tensor, scale_u8: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """Decode batched `[..., rows, cols/2]` MXFP4 uint8 + `[..., rows, cols/32]` UE8M0 scales to FP32."""
    lo = (w_u8 & 0x0F).to(torch.long)
    hi = ((w_u8 >> 4) & 0x0F).to(torch.long)
    vals = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(*w_u8.shape[:-1], w_u8.shape[-1] * 2)
    su = scale_u8.to(torch.int32)
    scales = torch.where(su == 0, torch.zeros_like(su, dtype=torch.float32), torch.ldexp(torch.ones_like(su, dtype=torch.float32), su - 127))
    return vals * scales.repeat_interleave(32, dim=-1)


def clamped_relu2(x: torch.Tensor) -> torch.Tensor:
    """Exact Mistral ML5 activation `relu(bf16(16 * tanh(x / 16)))^2` matching `src/nemochonk/kernels.zig:41`."""
    t = (16.0 * torch.tanh(x / 16.0)).to(torch.bfloat16).float()
    return F.relu(t).square()


def compute_optimal_tile_scales_batch(w_tile: torch.Tensor, cb: torch.Tensor, cb_n2h: torch.Tensor, cb_rms: float) -> torch.Tensor:
    """Alternating MSE-optimal per-row scale `[B, M, 1]` for `[B, M, 256]` tile."""
    b, m, k = w_tile.shape
    sigma = w_tile.std(dim=-1, keepdim=True).clamp_min(1e-8)
    s = sigma / max(cb_rms, 1e-6)
    w8 = w_tile.reshape(b, m, k // 8, 8)
    for _ in range(4):
        z = w8 / s.unsqueeze(-1)
        sgn = torch.where(z >= 0.0, 1.0, -1.0)
        best = (z.abs() @ cb.T - cb_n2h).argmax(dim=-1)
        q_int = (sgn * cb[best]).reshape(b, m, k)
        s = (w_tile * q_int).sum(dim=-1, keepdim=True) / (q_int * q_int).sum(dim=-1, keepdim=True).clamp_min(1.0)
    return s.clamp_min(1e-8)


def _batched_ldlq_upper(h_rot: torch.Tensor, damp_frac: float = 0.01) -> torch.Tensor:
    """Compute upper Cholesky factor `U` of `H_rot^{-1}` for `[B, K, K]` with per-item damping fallback."""
    b, k, _ = h_rot.shape
    eye = torch.eye(k, device=h_rot.device, dtype=torch.float32)
    diag_mean = h_rot.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
    h_base = h_rot + (damp_frac * diag_mean) * eye.unsqueeze(0)
    try:
        l_h = torch.linalg.cholesky(h_base)
        h_inv = torch.cholesky_inverse(l_h)
        return torch.linalg.cholesky(h_inv, upper=True)
    except RuntimeError:
        u_list = []
        for i in range(b):
            hi = h_base[i]
            dm = float(diag_mean[i].item())
            ui = None
            for extra_d in (0.0, 0.05, 0.15, 0.5):
                try:
                    ht = hi if extra_d == 0.0 else (hi + (extra_d * dm) * eye)
                    lh = torch.linalg.cholesky(ht)
                    hi_inv = torch.cholesky_inverse(lh)
                    ui = torch.linalg.cholesky(hi_inv, upper=True)
                    break
                except RuntimeError:
                    continue
            if ui is None:
                ui = eye
            u_list.append(ui)
        return torch.stack(u_list, dim=0)


def quantize_batch_g8i8_packed(
    w_batch: torch.Tensor,
    h_batch: torch.Tensor,
    rht_signs: torch.Tensor,
    cb: torch.Tensor,
    damp_frac: float = 0.01,
) -> tuple[torch.Tensor, np.ndarray]:
    """Batched GPU `Block-LDLQ` + exact joint per-tile refit -> native `g8i8` (`[B, M, K/256, 66]` u8).

    Bit-identical to running `quantize_matrix_g8i8_packed` one matrix at a time!
    """
    b, m, k = w_batch.shape
    assert k % 256 == 0
    n_blk = k // 256
    dev = w_batch.device

    cb_n2h = 0.5 * (cb * cb).sum(dim=-1)
    cb_rms = float(torch.sqrt((cb * cb).mean()).item())
    bit_weights = (1 << torch.arange(8, device=dev, dtype=torch.int32)).to(torch.uint8)

    w_rot = block_rht(w_batch.float(), rht_signs)
    h_rot = rotate_hessian_rht_batch(h_batch.float(), rht_signs)
    u_mat = _batched_ldlq_upper(h_rot, damp_frac=damp_frac)

    w_work = w_rot.clone()
    wq_rot = torch.empty_like(w_rot)
    tile_scales = torch.empty((b, m, n_blk), device=dev, dtype=torch.float32)
    idx_all = torch.empty((b, m, n_blk, 32), device=dev, dtype=torch.uint8)
    sgn_all = torch.empty((b, m, n_blk, 32), device=dev, dtype=torch.uint8)

    cur_s = compute_optimal_tile_scales_batch(w_work[:, :, 0:256], cb, cb_n2h, cb_rms)
    tile_scales[:, :, 0] = cur_s.squeeze(-1)

    for j in range(0, k, 8):
        blk_i = j // 256
        vec_i = (j % 256) // 8
        if j > 0 and (j % 256 == 0):
            cur_s = compute_optimal_tile_scales_batch(w_work[:, :, j : j + 256], cb, cb_n2h, cb_rms)
            tile_scales[:, :, blk_i] = cur_s.squeeze(-1)
        blk = w_work[:, :, j : j + 8]  # [B, M, 8]
        z = blk / cur_s
        neg = z < 0.0
        sgn = torch.where(neg, -1.0, 1.0)
        best = (z.abs() @ cb.T - cb_n2h).argmax(dim=-1)  # [B, M]
        idx_all[:, :, blk_i, vec_i] = best.to(torch.uint8)
        sgn_all[:, :, blk_i, vec_i] = (neg.to(torch.uint8) * bit_weights).sum(dim=-1).to(torch.uint8)
        q_blk = sgn * cb[best] * cur_s
        wq_rot[:, :, j : j + 8] = q_blk
        if j + 8 < k:
            err = blk - q_blk  # [B, M, 8]
            u_jj = u_mat[:, j : j + 8, j : j + 8]  # [B, 8, 8]
            u_jrest = u_mat[:, j : j + 8, j + 8 :]  # [B, 8, rem]
            err_scaled = torch.linalg.solve_triangular(u_jj, err.transpose(-1, -2), upper=True).transpose(-1, -2)
            w_work[:, :, j + 8 :] -= torch.bmm(err_scaled, u_jrest)

    # Exact joint closed-form per-tile scale refit against FULL H_rot!
    wh_all = torch.bmm(w_rot, h_rot)  # [B, M, K]
    g_mat = torch.zeros((b, m, n_blk, n_blk), device=dev, dtype=torch.float32)
    rhs = torch.zeros((b, m, n_blk), device=dev, dtype=torch.float32)
    for a in range(n_blk):
        sa, ea = a * 256, (a + 1) * 256
        qa = wq_rot[:, :, sa:ea]
        rhs[:, :, a] = (wh_all[:, :, sa:ea] * qa).sum(dim=-1)
        for bi in range(a, n_blk):
            sb, eb = bi * 256, (bi + 1) * 256
            qb = wq_rot[:, :, sb:eb]
            val = (torch.bmm(qa, h_rot[:, sa:ea, sb:eb]) * qb).sum(dim=-1)
            g_mat[:, :, a, bi] = val
            g_mat[:, :, bi, a] = val
    g_diag = g_mat.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).clamp_min(1e-8)
    g_mat = g_mat + (1e-5 * g_diag).unsqueeze(-1) * torch.eye(n_blk, device=dev, dtype=torch.float32)
    alphas = torch.linalg.solve(g_mat, rhs.unsqueeze(-1)).squeeze(-1).clamp(0.5, 1.5)  # [B, M, n_blk]

    tile_scales = tile_scales * alphas
    for a in range(n_blk):
        wq_rot[:, :, a * 256 : (a + 1) * 256] *= alphas[:, :, a : a + 1]

    scales_f16 = tile_scales.to(torch.float16)
    out_u8 = torch.empty((b, m, n_blk, 66), device=dev, dtype=torch.uint8)
    out_u8[:, :, :, 0:2] = scales_f16.view(torch.uint8).reshape(b, m, n_blk, 2)
    out_u8[:, :, :, 2::2] = idx_all
    out_u8[:, :, :, 3::2] = sgn_all
    return block_rht_inv(wq_rot, rht_signs), out_u8.cpu().numpy()


def _rclone_lsf(remote: str) -> set[str]:
    if not remote:
        return set()
    res = subprocess.run(["rclone", "lsf", remote], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return set()
    return {ln.strip() for ln in res.stdout.splitlines() if ln.strip()}


def _upload_layer_task(bin_path: Path, done_path: Path, remote_dir: str, remove_local_bin: bool) -> None:
    t0 = time.perf_counter()
    # Commit order: upload binary payload FIRST, then done.json LAST!
    subprocess.run(
        ["rclone", "copyto", *_RCLONE_FLAGS, str(bin_path), f"{remote_dir}/{bin_path.name}"],
        check=True,
    )
    subprocess.run(
        ["rclone", "copyto", *_RCLONE_FLAGS, str(done_path), f"{remote_dir}/{done_path.name}"],
        check=True,
    )
    if remove_local_bin and bin_path.exists():
        bin_path.unlink()
    print(f"  [Drive OK] uploaded {bin_path.name} + {done_path.name} in {time.perf_counter()-t0:.1f}s", flush=True)


def run_self_test() -> None:
    """Verify codebook SHA, batched==unbatched parity, and clamped_relu2 on CPU in <2s."""
    dev = torch.device("cpu")
    cb = load_g8i8_codebook(dev)
    assert cb.shape == (256, 8) and float(cb.min()) == 6.0 and float(cb.max()) == 63.0
    signs = make_sealkv_rht256_signs(512, dev)
    torch.manual_seed(0)
    w = torch.randn((2, 32, 512))
    x0 = torch.randn((128, 512))
    x1 = torch.randn((128, 512)) * 2.0
    h = torch.stack([(x0.T @ x0) / 128.0, (x1.T @ x1) / 128.0], dim=0)
    wq_b, raw_b = quantize_batch_g8i8_packed(w, h, signs, cb)
    wq_0, raw_0 = quantize_batch_g8i8_packed(w[0:1], h[0:1], signs, cb)
    wq_1, raw_1 = quantize_batch_g8i8_packed(w[1:2], h[1:2], signs, cb)
    assert np.array_equal(raw_b[0], raw_0[0]), "Batch item 0 mismatch!"
    assert np.array_equal(raw_b[1], raw_1[0]), "Batch item 1 mismatch!"
    assert torch.allclose(wq_b[0], wq_0[0], atol=1e-5) and torch.allclose(wq_b[1], wq_1[0], atol=1e-5)
    cos0 = float(F.cosine_similarity(w[0].reshape(-1), wq_b[0].reshape(-1), dim=0).item())
    y = clamped_relu2(torch.tensor([-2.0, 0.0, 1.0, 40.0]))
    assert float(y[0]) == 0.0 and float(y[1]) == 0.0 and 0.9 < float(y[2]) < 1.1 and 245.0 < float(y[3]) < 260.0
    print(f"SELF-TEST PASSED: LUT SHA={EXPECTED_LUT_SHA256[:12]}... | batched==single bit-exact | cos={cos0:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--cal-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("/content/out/layers"))
    parser.add_argument("--drive-remote", type=str, default="", help="rclone remote dir, e.g. gdrive:neutrino/nemochonk/g8i8/v1/layers")
    parser.add_argument("--layers", type=str, default="all", help="'all', 'mtp', 'all+mtp', or comma-separated layer IDs (e.g. '5' or '5,7,9,mtp')")
    parser.add_argument("--batch-experts", type=int, default=16, help="Experts quantized in parallel on GPU (16 or 32 on 80GB)")
    parser.add_argument("--keep-local-bins", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    assert args.model_dir is not None, "--model-dir is required"
    t_all = time.perf_counter()
    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cb = load_g8i8_codebook(device)
    lut_mxfp4 = _E2M1_LUT.to(device)
    signs_w1 = make_sealkv_rht256_signs(LATENT_DIM, device)
    signs_w2 = make_sealkv_rht256_signs(HIDDEN_DIM, device)
    lut_sha_prefix = bytes.fromhex(EXPECTED_LUT_SHA256)[:24]

    weight_map: dict[str, str] = json.loads((args.model_dir / "consolidated.safetensors.index.json").read_text())["weight_map"]
    shard_handles: dict[str, object] = {}

    def get_tensor(key: str) -> torch.Tensor:
        fname = weight_map[key]
        if fname not in shard_handles:
            shard_handles[fname] = safe_open(str(args.model_dir / fname), framework="pt", device="cpu")
        return shard_handles[fname].get_tensor(key)

    # Optional real multilingual calibration captured by `nemochonk-cal`
    cal_x_mm = None
    cal_k_mm = None
    cal_mode = "FEED_only"
    if args.cal_dir is not None and (args.cal_dir / "nemochonk_cal_x.f16").exists():
        cal_x_mm = np.memmap(args.cal_dir / "nemochonk_cal_x.f16", dtype=np.float16, mode="r")
        n_tok = cal_x_mm.size // (len(MOE_LAYERS) * LATENT_DIM)
        cal_x_mm = cal_x_mm.reshape(len(MOE_LAYERS), n_tok, LATENT_DIM)
        cal_k_mm = np.memmap(args.cal_dir / "nemochonk_cal_topk.u32", dtype=np.uint32, mode="r").reshape(len(MOE_LAYERS), n_tok, TOP_K)
        cal_mode = f"real_{n_tok}t+FEED"

    if args.layers == "all":
        target_layers: list[int] = list(MOE_LAYERS)
    elif args.layers == "all+mtp":
        target_layers = list(MOE_LAYERS) + [-1]
    else:
        target_layers = [-1 if x.strip() == "mtp" else int(x.strip()) for x in args.layers.split(",") if x.strip()]
    remote_done = _rclone_lsf(args.drive_remote) if args.drive_remote else set()
    print(
        f"=== NEMOCHONK-95B G8I8 QUANT ({len(target_layers)} layers, B={args.batch_experts}, cal={cal_mode}, "
        f"drive_done={len(remote_done)}, GPU={torch.cuda.get_device_name(0)}) ===",
        flush=True,
    )

    upload_pool = ThreadPoolExecutor(max_workers=1)
    pending_upload: Future | None = None
    w1_bytes_exp = HIDDEN_DIM * (LATENT_DIM // 256) * 66  # 811,008 B
    w2_bytes_exp = LATENT_DIM * (HIDDEN_DIM // 256) * 66  # 811,008 B

    try:
        for li in target_layers:
            is_mtp = li == -1
            tag = "mtp" if is_mtp else f"{li:02d}"
            prefix = "mtp_layers.0" if is_mtp else f"layers.{li}"
            done_name = f"blk.{tag}.done.json"
            bin_name = f"blk.{tag}.g8i8.bin"
            done_path = args.out_dir / done_name
            bin_path = args.out_dir / bin_name
            if done_name in remote_done or done_path.exists():
                print(f"  [Layer {tag}] SKIP (already completed)", flush=True)
                continue

            tl = time.perf_counter()
            moe_slot = -1 if is_mtp else MOE_LAYERS.index(li)

            # 1) Build augmented calibration inputs (real latent tokens + FEED router-differencing projected through exact down_proj+norm!)
            w_gate = get_tensor(f"{prefix}.gate.weight").float().to(device)  # [512, 3072]
            r_bias = get_tensor(f"{prefix}.router_biases").float().to(device)  # [512]
            w_down_proj = get_tensor(f"{prefix}.routed_expert_down_proj.weight").float().to(device)  # [768, 3072]
            norm_lat = get_tensor(f"{prefix}.routed_expert_norm.weight").float().to(device)  # [768]

            gen = torch.Generator(device=device).manual_seed(900 + (999 if is_mtp else li))
            n_syn = 4096
            ri = torch.randint(0, N_EXPERTS, (n_syn,), generator=gen, device=device)
            rj = (ri + torch.randint(1, N_EXPERTS, (n_syn,), generator=gen, device=device)) % N_EXPERTS
            x_syn_3072 = w_gate[ri] - w_gate[rj]
            x_syn_3072 = x_syn_3072 / x_syn_3072.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            # Project FEED vectors into exact normalized 768-dim latent space!
            h_syn_raw = F.linear(x_syn_3072, w_down_proj)
            h_syn = (h_syn_raw / h_syn_raw.pow(2).mean(dim=-1, keepdim=True).add(1e-5).sqrt()) * norm_lat
            syn_scores = torch.sigmoid(F.linear(x_syn_3072, w_gate)) + r_bias[None, :]
            syn_topk = torch.topk(syn_scores, k=TOP_K, dim=-1).indices  # [n_syn, 10]

            if (not is_mtp) and cal_x_mm is not None and cal_k_mm is not None:
                h_real = torch.from_numpy(np.array(cal_x_mm[moe_slot], dtype=np.float32)).to(device)
                real_topk = torch.from_numpy(np.array(cal_k_mm[moe_slot], dtype=np.int64)).to(device)
                # Scale synthetic latent RMS to real latent RMS
                real_rms = float(h_real.pow(2).mean().sqrt().item())
                syn_rms = float(h_syn.pow(2).mean().sqrt().clamp_min(1e-6).item())
                h_syn = h_syn * (real_rms / syn_rms)
                h_aug = torch.cat([h_real, h_syn], dim=0)
                all_topk = torch.cat([real_topk, syn_topk], dim=0)
                counts_real = np.bincount(cal_k_mm[moe_slot].reshape(-1), minlength=N_EXPERTS)
                top64_hot = np.argsort(-counts_real)[:64].tolist()
            else:
                h_aug = h_syn
                all_topk = syn_topk
                top64_hot = []

            h_layer_in = (h_aug.T @ h_aug) / h_aug.shape[0]  # [768, 768]

            # Pre-load raw MXFP4 bytes for all 512 experts of this layer (`~1.6 GiB` CPU RAM!)
            w1_u8 = torch.stack([get_tensor(f"{prefix}.experts.{e}.w1.weight") for e in range(N_EXPERTS)], dim=0)
            w1_sc = torch.stack([get_tensor(f"{prefix}.experts.{e}.w1.weight_scale") for e in range(N_EXPERTS)], dim=0)
            w2_u8 = torch.stack([get_tensor(f"{prefix}.experts.{e}.w2.weight") for e in range(N_EXPERTS)], dim=0)
            w2_sc = torch.stack([get_tensor(f"{prefix}.experts.{e}.w2.weight_scale") for e in range(N_EXPERTS)], dim=0)

            # Build per-expert token index lists once
            exp_tok_idx: list[torch.Tensor] = [torch.nonzero((all_topk == e).any(dim=-1), as_tuple=False).squeeze(-1) for e in range(N_EXPERTS)]

            # 2) Pass 1: compute layer-level mid Hessian H_layer_mid [4096, 4096] across all 512 experts
            h_layer_mid = torch.zeros((HIDDEN_DIM, HIDDEN_DIM), device=device, dtype=torch.float32)
            tot_mid = 0
            bs = args.batch_experts
            for e0 in range(0, N_EXPERTS, bs):
                e1 = min(N_EXPERTS, e0 + bs)
                w1_b = decode_mxfp4_batch(w1_u8[e0:e1].to(device), w1_sc[e0:e1].to(device), lut_mxfp4)
                for bi_idx, e in enumerate(range(e0, e1)):
                    tidx = exp_tok_idx[e]
                    if tidx.numel() > 0:
                        xm = clamped_relu2(F.linear(h_aug[tidx], w1_b[bi_idx]))
                        h_layer_mid += xm.T @ xm
                        tot_mid += int(tidx.numel())
                del w1_b
            h_layer_mid /= max(1, tot_mid)

            # 3) Pass 2: batched GPU Block-LDLQ + joint refit for w1 and w2!
            w1_out_arr = np.empty((N_EXPERTS, HIDDEN_DIM, LATENT_DIM // 256, 66), dtype=np.uint8)
            w2_out_arr = np.empty((N_EXPERTS, LATENT_DIM, HIDDEN_DIM // 256, 66), dtype=np.uint8)
            dot_w1 = norm_w1 = norm_q1 = 0.0
            dot_w2 = norm_w2 = norm_q2 = 0.0

            for e0 in range(0, N_EXPERTS, bs):
                e1 = min(N_EXPERTS, e0 + bs)
                cur_b = e1 - e0
                w1_b = decode_mxfp4_batch(w1_u8[e0:e1].to(device), w1_sc[e0:e1].to(device), lut_mxfp4)  # [B, 4096, 768]
                w2_b = decode_mxfp4_batch(w2_u8[e0:e1].to(device), w2_sc[e0:e1].to(device), lut_mxfp4)  # [B, 768, 4096]

                h_in_list = []
                h_mid_list = []
                for bi_idx, e in enumerate(range(e0, e1)):
                    tidx = exp_tok_idx[e]
                    ne = float(tidx.numel())
                    if ne > 0.0:
                        xe = h_aug[tidx]
                        xm = clamped_relu2(F.linear(xe, w1_b[bi_idx]))
                        lam = ne / (ne + 256.0)
                        h_in_list.append(lam * ((xe.T @ xe) / ne) + (1.0 - lam) * h_layer_in)
                        h_mid_list.append(lam * ((xm.T @ xm) / ne) + (1.0 - lam) * h_layer_mid)
                    else:
                        h_in_list.append(h_layer_in)
                        h_mid_list.append(h_layer_mid)
                h_in_b = torch.stack(h_in_list, dim=0)    # [B, 768, 768]
                h_mid_b = torch.stack(h_mid_list, dim=0)  # [B, 4096, 4096]

                wq1_b, raw1_b = quantize_batch_g8i8_packed(w1_b, h_in_b, signs_w1, cb)
                w1_out_arr[e0:e1] = raw1_b
                dot_w1 += float((w1_b * wq1_b).sum().item())
                norm_w1 += float((w1_b * w1_b).sum().item())
                norm_q1 += float((wq1_b * wq1_b).sum().item())
                del w1_b, wq1_b, h_in_b

                wq2_b, raw2_b = quantize_batch_g8i8_packed(w2_b, h_mid_b, signs_w2, cb)
                w2_out_arr[e0:e1] = raw2_b
                dot_w2 += float((w2_b * wq2_b).sum().item())
                norm_w2 += float((w2_b * w2_b).sum().item())
                norm_q2 += float((wq2_b * wq2_b).sum().item())
                del w2_b, wq2_b, h_mid_b

                if (e1 % 128 == 0) or (e1 == N_EXPERTS):
                    print(f"    [L{tag} experts {e1:3d}/512 | {time.perf_counter()-tl:.1f}s | peak={torch.cuda.max_memory_allocated()/1024**3:.2f} GiB]", flush=True)

            cos_w1 = dot_w1 / max(1e-12, (norm_w1**0.5) * (norm_q1**0.5))
            cos_w2 = dot_w2 / max(1e-12, (norm_w2**0.5) * (norm_q2**0.5))

            # 4) Write atomic layer binary `blk.<LL>.g8i8.bin` + SHA-256 `blk.<LL>.done.json`
            w1_bytes = N_EXPERTS * w1_bytes_exp
            w2_bytes = N_EXPERTS * w2_bytes_exp
            hdr_layer_id = 0xFFFFFFFF if is_mtp else li
            hdr = struct.pack("<8sIIIIQQ24s", b"NCG8I801", hdr_layer_id, N_EXPERTS, LATENT_DIM, HIDDEN_DIM, w1_bytes, w2_bytes, lut_sha_prefix)
            assert len(hdr) == 64

            tmp_bin = bin_path.with_suffix(".bin.tmp")
            hasher = hashlib.sha256()
            with tmp_bin.open("wb") as f:
                f.write(hdr)
                hasher.update(hdr)
                b1 = w1_out_arr.tobytes()
                assert len(b1) == w1_bytes
                f.write(b1)
                hasher.update(b1)
                b2 = w2_out_arr.tobytes()
                assert len(b2) == w2_bytes
                f.write(b2)
                hasher.update(b2)
            os.replace(tmp_bin, bin_path)

            layer_elapsed = time.perf_counter() - tl
            meta = {
                "layer_id": li,
                "file": bin_name,
                "size_bytes": bin_path.stat().st_size,
                "sha256": hasher.hexdigest(),
                "cos_w1": round(cos_w1, 6),
                "cos_w2": round(cos_w2, 6),
                "elapsed_s": round(layer_elapsed, 2),
                "cal_mode": cal_mode,
                "lut_sha256": EXPECTED_LUT_SHA256,
                "top64_hot_experts": top64_hot,
            }
            tmp_done = done_path.with_suffix(".json.tmp")
            tmp_done.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_done, done_path)

            print(
                f"  [Layer {tag} DONE | cos_w1={cos_w1:.4f} cos_w2={cos_w2:.4f} | {layer_elapsed:.1f}s "
                f"| total={time.perf_counter()-t_all:.1f}s | {bin_path.stat().st_size/1024**2:.1f} MiB]",
                flush=True,
            )

            # Wait for previous layer upload before queueing next (bounds /content SSD to <= 2 layers!)
            if pending_upload is not None:
                pending_upload.result()
                pending_upload = None
            if args.drive_remote:
                pending_upload = upload_pool.submit(
                    _upload_layer_task, bin_path, done_path, args.drive_remote, not args.keep_local_bins
                )

            del w1_u8, w1_sc, w2_u8, w2_sc, w1_out_arr, w2_out_arr, h_layer_in, h_layer_mid, h_aug
            torch.cuda.empty_cache()

        if pending_upload is not None:
            pending_upload.result()
    finally:
        upload_pool.shutdown(wait=True)

    print(f"\nALL REQUESTED LAYERS COMPLETE in {time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
