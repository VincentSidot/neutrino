#!/usr/bin/env python3
"""Exact PyTorch reference runner & numerical dumper for NemoChonk-Nano-95B-A7B.

Follows the official Mistral Large 5 (ML5) vLLM math bit-for-bit:
  - 3-stream Wide Residual (write_s = 2*sigmoid(w), ret_s = 1 - 0.1*sigmoid(-r),
    read_s = sigmoid(rd), RMSNorm eps=1e-5).
  - 40 decoder blocks parsed from `hybrid_layer_pattern` (72 sublayers):
      32 x GDP linear attention (H=3 Householder updates, causal conv1d k=4 + SiLU,
        FP32 state [24, 64, 128], softplus log decay, norm_before_gate=False o_norm)
       8 x NoPE Sparse MQA (16 Q / 1 KV head, dim=256, scale=1/sqrt(256), topk=2048)
       4 x Dense FFN (12288, clamped_relu2(16.0))
      28 x Shortcut Latent MoE (reads pre-attention wide residual! latent=768,
        512 MXFP4 experts top-10 normalized sigmoid + router_biases * 3.16,
        clamped_relu2(16.0), latent RMSNorm + up_proj + post-attention shared expert).
  - Final WideResidualReadout -> RMSNorm -> FP32 LM head.

Keeps dense weights in BF16 on GPU (~8.2 GiB VRAM, well under 22 GiB) and reads
only the active top-10 MXFP4 routed experts per token from mmap'd safetensors.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

DEFAULT_MODEL = (
    "/home/vsidot/.cache/huggingface/hub/"
    "models--mistralai--NemoChonk-Nano-95B-A7B-Preview/"
    "snapshots/734979ee6f2e51b194a223139ce58b00f7a6dde2"
)
DEFAULT_OUT = os.path.expanduser("~/.local/share/neutrino/ref/nemochonk_nano_95b")

E2M1_LUT = torch.tensor(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=torch.float32,
)


class TekkenSimple:
    """Minimal Tekken v15 encoder/decoder directly from tekken.json."""

    def __init__(self, path: str) -> None:
        data = json.load(open(path, "r", encoding="utf-8"))
        cfg = data["config"]
        self.num_special = int(cfg["default_num_special_tokens"])
        self.special_id_to_str: dict[int, str] = {}
        self.special_str_to_id: dict[str, int] = {}
        for sp in data["special_tokens"]:
            tid = int(sp["rank"])
            s = sp["token_str"]
            self.special_id_to_str[tid] = s
            self.special_str_to_id[s] = tid
        self.id_to_bytes: dict[int, bytes] = {}
        self.bytes_to_rank: dict[bytes, int] = {}
        for v in data["vocab"]:
            rank = int(v["rank"])
            b = base64.b64decode(v["token_bytes"])
            self.id_to_bytes[self.num_special + rank] = b
            self.bytes_to_rank[b] = rank

    def _bpe_bytes(self, piece: bytes) -> list[int]:
        parts = [bytes([b]) for b in piece]
        while len(parts) > 1:
            best_rank = None
            best_idx = -1
            for i in range(len(parts) - 1):
                merged = parts[i] + parts[i + 1]
                r = self.bytes_to_rank.get(merged)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_idx = i
            if best_idx < 0:
                break
            parts[best_idx] = parts[best_idx] + parts[best_idx + 1]
            del parts[best_idx + 1]
        return [self.num_special + self.bytes_to_rank[p] for p in parts]

    def encode_plain(self, text: str) -> list[int]:
        """Encode plain ASCII/UTF-8 text (word-chunked like Tekken regex)."""
        import re

        # Simple word+punct split matching Tekken on standard English/French text
        chunks = re.findall(r" ?[A-Za-zÀ-ÿ]+|[0-9]{1,3}| ?[^A-Za-zÀ-ÿ0-9\s]+|\s+", text)
        ids: list[int] = []
        for c in chunks:
            ids.extend(self._bpe_bytes(c.encode("utf-8")))
        return ids

    def decode(self, ids: list[int]) -> str:
        out = bytearray()
        for tid in ids:
            if tid in self.special_id_to_str:
                out.extend(self.special_id_to_str[tid].encode("utf-8"))
            elif tid in self.id_to_bytes:
                out.extend(self.id_to_bytes[tid])
        return out.decode("utf-8", errors="replace")


def parse_blocks(pattern: str) -> list[dict]:
    """Parse ML5 hybrid_layer_pattern into 40 logical decoder blocks + sublayer indices."""
    blocks = []
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        assert ch in ("M", "*"), f"Unexpected mixer char {ch} at {i}"
        blk = {
            "block_idx": len(blocks),
            "mixer_sublayer": i,
            "mixer": "gdp" if ch == "M" else "mqa",
            "ffn": "none",
            "ffn_sublayer": None,
        }
        if i + 1 < n and pattern[i + 1] in ("-", "E"):
            if pattern[i + 1] == "-":
                blk["ffn"] = "dense"
                blk["ffn_sublayer"] = i + 1
            else:
                blk["ffn"] = "moe"
                # Shortcut MoE weights live under the mixer sublayer index!
                blk["ffn_sublayer"] = i
            i += 2
        else:
            i += 1
        blocks.append(blk)
    return blocks


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd).to(weight.dtype) * weight


def wide_read_norm(
    streams: torch.Tensor, read_logit: torch.Tensor, norm_w: torch.Tensor, eps: float = 1e-5
) -> torch.Tensor:
    # streams: [3, D]
    factors = torch.sigmoid(read_logit.float())  # [3]
    mixed = (factors[:, None] * streams.float()).sum(dim=0)  # [D]
    return rms_norm(mixed.to(norm_w.dtype), norm_w, eps=eps)


def wide_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float = 0.1,
) -> torch.Tensor:
    w = torch.sigmoid(write_logit.float()) * 2.0  # [3]
    r = 1.0 - max_forget * torch.sigmoid(-retention_logit.float())  # [3]
    out = streams.float() * r[:, None] + update.float()[None, :] * w[:, None]
    return out.to(streams.dtype)


def clamped_relu2(x: torch.Tensor, limit: float = 16.0) -> torch.Tensor:
    clamped = (limit * torch.tanh(x.float() / limit)).to(torch.bfloat16)
    return F.relu(clamped).pow(2)


def dequant_mxfp4(weight_u8: torch.Tensor, scale_u8: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """Dequantize [N, K/2] uint8 MXFP4 (even=lo, odd=hi) + [N, K/32] E8M0 -> BF16 [N, K]."""
    lo = lut[(weight_u8 & 0x0F).int()]
    hi = lut[(weight_u8 >> 4).int()]
    vals = torch.stack((lo, hi), dim=-1).view(scale_u8.shape[0], scale_u8.shape[1], 32)
    scale_f32 = (scale_u8.to(torch.int32) << 23).view(torch.float32)
    return (vals * scale_f32.unsqueeze(-1)).view(scale_u8.shape[0], -1).to(torch.bfloat16)


class ShardedSafetensors:
    def __init__(self, model_dir: str) -> None:
        self.model_dir = model_dir
        idx = json.load(open(os.path.join(model_dir, "consolidated.safetensors.index.json")))
        self.weight_map: dict[str, str] = idx["weight_map"]
        self.files: dict[str, object] = {}
        for fn in sorted(set(self.weight_map.values())):
            self.files[fn] = safe_open(os.path.join(model_dir, fn), framework="pt", device="cpu")

    def get(self, name: str, device: torch.device | str = "cuda") -> torch.Tensor:
        fn = self.weight_map[name]
        t = self.files[fn].get_tensor(name)
        return t.to(device=device) if device != "cpu" else t

    def get_row(self, name: str, row: int) -> torch.Tensor:
        fn = self.weight_map[name]
        return self.files[fn].get_slice(name)[row]


def preload_dense_gpu(st: ShardedSafetensors, blocks: list[dict], device: torch.device) -> dict[str, torch.Tensor]:
    """Load all non-expert, non-vision, non-MTP dense weights onto GPU (~8.2 GiB BF16)."""
    t0 = time.time()
    cache: dict[str, torch.Tensor] = {}
    needed: list[str] = [
        "norm.weight",
        "wide_residual_readout.read_logit",
        "output.weight",
    ]
    for name in st.weight_map:
        if not name.startswith("layers."):
            continue
        if ".experts." in name or name.endswith(".qscale_weight"):
            continue
        needed.append(name)

    total_bytes = 0
    for name in needed:
        t = st.get(name, device=device)
        cache[name] = t
        total_bytes += t.numel() * t.element_size()

    print(
        f"[load] Loaded {len(cache)} dense tensors to GPU: "
        f"{total_bytes / 1024**3:.2f} GiB in {time.time() - t0:.1f}s "
        f"(VRAM alloc={torch.cuda.memory_allocated()/1024**3:.2f} GiB)"
    )
    return cache


@torch.no_grad()
def run_reference(
    model_dir: str,
    out_dir: str,
    prompt: str,
    gen_tokens: int,
    use_chat: bool,
) -> None:
    device = torch.device("cuda")
    lut = E2M1_LUT.to(device)
    params = json.load(open(os.path.join(model_dir, "params.json")))
    blocks = parse_blocks(params["hybrid_layer_pattern"])
    print(f"[arch] Parsed {len(blocks)} blocks: "
          f"{sum(b['mixer']=='gdp' for b in blocks)} GDP, "
          f"{sum(b['mixer']=='mqa' for b in blocks)} MQA, "
          f"{sum(b['ffn']=='dense' for b in blocks)} Dense, "
          f"{sum(b['ffn']=='moe' for b in blocks)} MoE, "
          f"{sum(b['ffn']=='none' for b in blocks)} MixerOnly")

    tok = TekkenSimple(os.path.join(model_dir, "tekken.json"))
    if use_chat:
        prompt_ids = [1, 3] + tok.encode_plain(prompt) + [4]  # <s>[INST]...[/INST]
    else:
        prompt_ids = [1] + tok.encode_plain(prompt)
    print(f"[prompt] ({len(prompt_ids)} tokens): {prompt_ids}")
    print(f"[prompt decoded]: {tok.decode(prompt_ids)!r}")

    st = ShardedSafetensors(model_dir)
    dense = preload_dense_gpu(st, blocks, device)

    dim = params["dim"]  # 3072
    eps = params["norm_eps"]  # 1e-5
    max_forget = params["residual"]["wide_residual"]["retention"]["max_forget"]  # 0.1
    clamp_scale = params["squared_relu_tanh_clamp_scale"]  # 16.0
    routed_scale = params["moe"]["routed_scale"]  # 3.16
    top_k = params["moe"]["num_experts_per_tok"]  # 10

    # GDP state per GDP block: conv_state [16896, 3] BF16, ssm_state [24, 64, 128] FP32
    gdp_conv: dict[int, torch.Tensor] = {}
    gdp_ssm: dict[int, torch.Tensor] = {}
    # MQA KV cache per MQA block: list of (k [256], v [256]) BF16
    mqa_k: dict[int, list[torch.Tensor]] = {}
    mqa_v: dict[int, list[torch.Tensor]] = {}
    for b in blocks:
        bi = b["block_idx"]
        if b["mixer"] == "gdp":
            gdp_conv[bi] = torch.zeros((3072 + 9216 + 4608, 3), dtype=torch.bfloat16, device=device)
            gdp_ssm[bi] = torch.zeros((24, 64, 128), dtype=torch.float32, device=device)
        else:
            mqa_k[bi] = []
            mqa_v[bi] = []

    dump_blocks = {0, 1, 2, 3, 4, 5, 6, 7, 39}
    os.makedirs(out_dir, exist_ok=True)
    router_dump: dict[str, dict] = {}

    def step_token(tid: int, pos: int, dump_this: bool) -> torch.Tensor:
        emb = st.get_row("tok_embeddings.weight", tid).to(device=device)  # [3072] BF16
        streams = emb.unsqueeze(0).repeat(3, 1).clone()  # [3, 3072] BF16
        if dump_this:
            emb.float().cpu().numpy().tofile(os.path.join(out_dir, "embed.f32"))

        for b in blocks:
            bi = b["block_idx"]
            ms = b["mixer_sublayer"]
            mp = f"layers.{ms}"

            # 1. Pre-attention reads (attention + optional shortcut MoE BEFORE attention write!)
            x_attn = wide_read_norm(
                streams,
                dense[f"{mp}.attention_connection.reader.read_logit"],
                dense[f"{mp}.attention_norm.weight"],
                eps=eps,
            )
            x_shortcut = None
            if b["ffn"] == "moe":
                x_shortcut = wide_read_norm(
                    streams,
                    dense[f"{mp}.shortcut_moe_reader.read_logit"],
                    dense[f"{mp}.shortcut_moe_pre_norm.weight"],
                    eps=eps,
                )

            # 2. Mixer (GDP or NoPE Sparse MQA)
            if b["mixer"] == "gdp":
                q = F.linear(x_attn, dense[f"{mp}.attention.wq.weight"])
                k = F.linear(x_attn, dense[f"{mp}.attention.wk.weight"])
                v = F.linear(x_attn, dense[f"{mp}.attention.wv.weight"])
                gate = F.linear(x_attn, dense[f"{mp}.attention.wo_gate.weight"])
                decay_logit = F.linear(x_attn, dense[f"{mp}.attention.w_decay.weight"])
                beta_logit = F.linear(x_attn, dense[f"{mp}.attention.w_beta.weight"])

                qkv_raw = torch.cat([q, k, v], dim=0)  # [16896]
                cw = torch.cat([
                    dense[f"{mp}.attention.q_conv1d.weight"],
                    dense[f"{mp}.attention.k_conv1d.weight"],
                    dense[f"{mp}.attention.v_conv1d.weight"],
                ], dim=0)  # [16896, 4]
                cs = gdp_conv[bi]  # [16896, 3]
                win = torch.cat([cs, qkv_raw.unsqueeze(1)], dim=1)  # [16896, 4]
                gdp_conv[bi] = win[:, 1:].contiguous()
                conv_out = (win.float() * cw.float()).sum(dim=1)
                qkv_act = F.silu(conv_out).to(torch.bfloat16)

                q_h = qkv_act[:3072].view(24, 128).float()
                k_h = qkv_act[3072 : 3072 + 9216].view(24, 3, 128).float()
                v_h = qkv_act[3072 + 9216 :].view(24, 3, 64).float()

                # L2 norm on q and k (FLA eps=1e-6), scale q by 1/sqrt(128)
                q_h = q_h * torch.rsqrt((q_h * q_h).sum(dim=-1, keepdim=True) + 1e-6) * (128.0 ** -0.5)
                k_h = k_h * torch.rsqrt((k_h * k_h).sum(dim=-1, keepdim=True) + 1e-6)

                a_log = dense[f"{mp}.attention.decay.A_log"].float()
                dt_bias = dense[f"{mp}.attention.decay.dt_bias"].float()
                log_decay = -torch.exp(a_log) * F.softplus(decay_logit.float() + dt_bias)
                alpha = torch.exp(log_decay)  # [24]
                beta = torch.sigmoid(beta_logit.float().view(24, 3))  # [24, 3]

                S = gdp_ssm[bi]  # [24, 64, 128] FP32
                S.mul_(alpha[:, None, None])
                for u in range(3):
                    ku = k_h[:, u, :]  # [24, 128]
                    vu = v_h[:, u, :]  # [24, 64]
                    bu = beta[:, u]    # [24]
                    v_pred = torch.bmm(S, ku.unsqueeze(-1)).squeeze(-1)  # [24, 64]
                    delta = bu[:, None] * (vu - v_pred)
                    S.add_(torch.bmm(delta.unsqueeze(-1), ku.unsqueeze(1)))
                out_h = torch.bmm(S, q_h.unsqueeze(-1)).squeeze(-1)  # [24, 64]

                # RMSNormGated with norm_before_gate=False, group_size=64, silu!
                gated = out_h * F.silu(gate.view(24, 64).float())
                rstd = torch.rsqrt(gated.pow(2).mean(dim=-1, keepdim=True) + eps)
                normed = (gated * rstd).reshape(1536).to(torch.bfloat16) * dense[f"{mp}.attention.o_norm.weight"]
                mixer_out = F.linear(normed, dense[f"{mp}.attention.wo.weight"])
            else:
                # NoPE Sparse MQA (for pos < 2048, all causal tokens are selected!)
                q = F.linear(x_attn, dense[f"{mp}.attention.wq.weight"]).view(16, 256)
                k = F.linear(x_attn, dense[f"{mp}.attention.wk.weight"])  # [256]
                v = F.linear(x_attn, dense[f"{mp}.attention.wv.weight"])  # [256]
                mqa_k[bi].append(k)
                mqa_v[bi].append(v)
                K = torch.stack(mqa_k[bi], dim=0).float()  # [T, 256]
                V = torch.stack(mqa_v[bi], dim=0).float()  # [T, 256]
                scores = torch.matmul(q.float(), K.T) * (256.0 ** -0.5)  # [16, T]
                probs = F.softmax(scores, dim=-1)
                attn_out = torch.matmul(probs, V).reshape(4096).to(torch.bfloat16)
                mixer_out = F.linear(attn_out, dense[f"{mp}.attention.wo.weight"])

            # 3. Write mixer_out into wide residual streams
            streams = wide_write(
                streams,
                mixer_out,
                dense[f"{mp}.attention_connection.writer.write_logit"],
                dense[f"{mp}.attention_connection.writer.discount.retention_logit"],
                max_forget=max_forget,
            )

            # 4. Optional FFN (Dense or Shortcut Latent MoE)
            if b["ffn"] == "dense":
                fp = f"layers.{b['ffn_sublayer']}"
                x_ffn = wide_read_norm(
                    streams,
                    dense[f"{fp}.ffn_connection.reader.read_logit"],
                    dense[f"{fp}.ffn_norm.weight"],
                    eps=eps,
                )
                h1 = clamped_relu2(F.linear(x_ffn, dense[f"{fp}.ffn.ffn.w1.weight"]), clamp_scale)
                ffn_out = F.linear(h1, dense[f"{fp}.ffn.ffn.w2.weight"])
                streams = wide_write(
                    streams,
                    ffn_out,
                    dense[f"{fp}.ffn_connection.writer.write_logit"],
                    dense[f"{fp}.ffn_connection.writer.discount.retention_logit"],
                    max_forget=max_forget,
                )
            elif b["ffn"] == "moe":
                assert x_shortcut is not None
                fp = f"layers.{b['ffn_sublayer']}"
                x_shared = wide_read_norm(
                    streams,
                    dense[f"{fp}.ffn_connection.reader.read_logit"],
                    dense[f"{fp}.ffn_norm.weight"],
                    eps=eps,
                )
                # Shared expert
                sh1 = clamped_relu2(F.linear(x_shared, dense[f"{fp}.shared_experts.w1.weight"]), clamp_scale)
                shared_out = F.linear(sh1, dense[f"{fp}.shared_experts.w2.weight"])

                # Router (FP32) from PRE-attention x_shortcut
                router_logits = F.linear(x_shortcut.float(), dense[f"{fp}.gate.weight"].float())
                scores = torch.sigmoid(router_logits)
                keys = scores + dense[f"{fp}.router_biases"].float()
                topk_vals, topk_idx = torch.topk(keys, top_k, dim=-1)
                sel_scores = scores.gather(0, topk_idx)
                weights = (sel_scores / sel_scores.sum()) * routed_scale

                if dump_this and bi in dump_blocks:
                    router_dump[f"block_{bi}"] = {
                        "sublayer": b["ffn_sublayer"],
                        "experts": [int(x) for x in topk_idx.tolist()],
                        "weights": [float(x) for x in weights.tolist()],
                    }

                # Latent down proj -> MXFP4 experts -> latent RMSNorm -> up proj
                routed_in = F.linear(x_shortcut, dense[f"{fp}.routed_expert_down_proj.weight"])  # [768]
                routed_acc = torch.zeros(768, dtype=torch.float32, device=device)
                for k_i in range(top_k):
                    eid = int(topk_idx[k_i].item())
                    ew = float(weights[k_i].item())
                    w1_u8 = st.get(f"{fp}.experts.{eid}.w1.weight", device=device)
                    w1_sc = st.get(f"{fp}.experts.{eid}.w1.weight_scale", device=device)
                    w2_u8 = st.get(f"{fp}.experts.{eid}.w2.weight", device=device)
                    w2_sc = st.get(f"{fp}.experts.{eid}.w2.weight_scale", device=device)
                    w1 = dequant_mxfp4(w1_u8, w1_sc, lut)
                    w2 = dequant_mxfp4(w2_u8, w2_sc, lut)
                    eh1 = clamped_relu2(F.linear(routed_in, w1), clamp_scale)
                    eo = F.linear(eh1, w2).float()
                    routed_acc.add_(eo, alpha=ew)

                routed_norm = rms_norm(
                    routed_acc.to(torch.bfloat16), dense[f"{fp}.routed_expert_norm.weight"], eps=eps
                )
                routed_out = F.linear(routed_norm, dense[f"{fp}.routed_expert_up_proj.weight"])

                streams = wide_write(
                    streams,
                    routed_out + shared_out,
                    dense[f"{fp}.ffn_connection.writer.write_logit"],
                    dense[f"{fp}.ffn_connection.writer.discount.retention_logit"],
                    max_forget=max_forget,
                )

            if dump_this and bi in dump_blocks:
                streams.float().cpu().numpy().tofile(
                    os.path.join(out_dir, f"block_{bi}_streams.f32")
                )

        # Final wide residual readout + RMSNorm + FP32 LM head
        final_h = wide_read_norm(
            streams,
            dense["wide_residual_readout.read_logit"],
            dense["norm.weight"],
            eps=eps,
        )
        logits = F.linear(final_h.float(), dense["output.weight"].float())
        if dump_this:
            final_h.float().cpu().numpy().tofile(os.path.join(out_dir, "final_norm.f32"))
            logits.float().cpu().numpy().tofile(os.path.join(out_dir, "logits.f32"))
        return logits

    # Prefill prompt tokens (dump intermediates on the LAST prompt token!)
    t0 = time.time()
    logits = None
    for idx, tid in enumerate(prompt_ids):
        is_last = idx == len(prompt_ids) - 1
        logits = step_token(tid, idx, dump_this=is_last)
        top1 = int(torch.argmax(logits).item())
        print(
            f"  prefill[{idx}] tok={tid:6d} ({tok.decode([tid])!r:14s}) "
            f"-> next={top1:6d} ({tok.decode([top1])!r}) max_logit={logits[top1].item():.3f}"
        )

    assert logits is not None
    gen_ids: list[int] = []
    pos = len(prompt_ids)
    for g in range(gen_tokens):
        next_tid = int(torch.argmax(logits).item())
        gen_ids.append(next_tid)
        if next_tid == 2:  # </s>
            break
        logits = step_token(next_tid, pos, dump_this=False)
        pos += 1

    dt = time.time() - t0
    gen_text = tok.decode(gen_ids)
    print(f"\n[GENERATED ({len(gen_ids)} tok, {dt:.1f}s)]:\n{gen_text}")

    # Save metadata + router dump
    meta = {
        "prompt": prompt,
        "use_chat": use_chat,
        "prompt_ids": prompt_ids,
        "gen_ids": gen_ids,
        "gen_text": gen_text,
        "dump_pos": len(prompt_ids) - 1,
        "dump_blocks": sorted(dump_blocks),
        "router": router_dump,
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[saved] Reference dump written to {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--gen", type=int, default=16)
    ap.add_argument("--chat", action="store_true")
    args = ap.parse_args()
    run_reference(args.model, args.out, args.prompt, args.gen, args.chat)


if __name__ == "__main__":
    main()
