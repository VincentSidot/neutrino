#!/usr/bin/env python3
"""Build a compact VoXtream3 `.vxp` (`VXP1`) voice prompt file on CPU.

Supports:
- Single clean clip (auto-converted to 24 kHz mono WAV, silence-trimmed,
  loudness-normalized, capped to <= 20 s).
- Multi-clip hybrid mode (`--spk-clips ...`): averages L2-normalized 192-dim
  speaker embeddings across multiple clean clips of the same speaker for
  stronger voice identity, while using the single cleanest expressive clip
  (`--prompt`) for Mimi `audio_tokens` (`6..12 s` recommended!).

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) so it never touches GPU VRAM.

Usage:
  uv run --offline --python 3.12 --with voxtream --with soundfile \
      tools/make_vxp.py --name custom_voice --prompt clean_10s.wav \
      --spk-clips clip1.wav clip2.wav clip3.wav
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
from voxtream.config import SpeechGeneratorConfig
from voxtream.generator import SpeechGenerator
from voxtream.resources import find_file


def prep_wav(src: Path, dst: Path, max_sec: float, trim_silence: bool) -> None:
    """Converts any audio file to clean 24 kHz mono PCM16 WAV."""
    filters = []
    if trim_silence:
        # Trim both leading and trailing silence so the VoXtream3 KV prefix never ends on dead air.
        filters.append(
            "silenceremove=start_periods=1:start_threshold=-42dB:start_silence=0.15"
        )
        filters.append("areverse")
        filters.append(
            "silenceremove=start_periods=1:start_threshold=-42dB:start_silence=0.10"
        )
        filters.append("areverse")
    # Gentle EBU R128 loudness normalization + high-pass rumble cut (70 Hz)
    filters.append("highpass=f=70")
    filters.append("loudnorm=I=-18:TP=-1.5:LRA=11")
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(src),
        "-af",
        ",".join(filters),
        "-ac",
        "1",
        "-ar",
        "24000",
        "-t",
        f"{max_sec:.2f}",
        str(dst),
    ]
    subprocess.run(cmd, check=True)


def save_vxp(path: Path, toks: np.ndarray, spk: np.ndarray) -> None:
    """Writes `VXP1` binary voice prompt (`[32, T]` u16 + `[192]` f32)."""
    toks_u16 = np.ascontiguousarray(toks, dtype=np.uint16)
    spk_f32 = np.ascontiguousarray(spk, dtype=np.float32)
    norm = float(np.linalg.norm(spk_f32))
    if norm > 1e-8:
        spk_f32 = spk_f32 / norm
    cb, t = toks_u16.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"VXP1")
        f.write(struct.pack("<III", cb, t, spk_f32.shape[0]))
        f.write(toks_u16.tobytes())
        f.write(spk_f32.tobytes())
    print(
        f"Wrote {path} ({path.stat().st_size} bytes): "
        f"cb={cb} frames={t} ({t / 12.5:.1f}s) spk_dim={spk_f32.shape[0]} spk_norm={np.linalg.norm(spk_f32):.4f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Build a VoXtream3 VXP1 voice prompt on CPU")
    ap.add_argument("--name", required=True, help="Output voice name (writes <out-dir>/<name>.vxp)")
    ap.add_argument(
        "--prompt",
        default=None,
        help="Primary clean reference audio (6-12s dry speech recommended for Mimi acoustic tokens; omit when using --styles)",
    )
    ap.add_argument(
        "--styles",
        nargs="*",
        default=[],
        help="Multi-style build (#105): style=clip.wav pairs (e.g. neutral=a.wav warm=b.wav excited=c.wav). Computes one shared averaged spk_emb and writes <name>_<style>.vxp (plus <name>.vxp for neutral).",
    )
    ap.add_argument(
        "--spk-clips",
        nargs="*",
        default=[],
        help="Optional extra clips of the same speaker to average into the 192-dim speaker embedding",
    )
    ap.add_argument("--max-sec", type=float, default=12.0, help="Max duration (seconds) for prompt audio_tokens (default 12s, cap 20s)")
    ap.add_argument("--no-trim", action="store_true", help="Disable leading silence trimming")
    ap.add_argument(
        "--out-dir",
        default=str(Path.home() / ".local/share/neutrino/voices"),
        help="Output directory for <name>.vxp",
    )
    args = ap.parse_args()

    max_sec = max(2.0, min(float(args.max_sec), 20.0))
    style_pairs: list[tuple[str, Path]] = []
    for raw_pair in args.styles:
        if "=" not in raw_pair:
            raise SystemExit(f"error: --styles entry must be style=path.wav, got: {raw_pair}")
        st_name, st_path_raw = raw_pair.split("=", 1)
        st_name = st_name.strip().lower()
        st_path = Path(st_path_raw).expanduser().resolve()
        if not st_name or not st_path.exists():
            raise SystemExit(f"error: invalid style clip: {raw_pair}")
        style_pairs.append((st_name, st_path))

    if not style_pairs and not args.prompt:
        raise SystemExit("error: provide either --prompt <clip.wav> or --styles style=clip.wav ...")

    prompt_src: Path | None = None
    if args.prompt:
        prompt_src = Path(args.prompt).expanduser().resolve()
        if not prompt_src.exists():
            raise SystemExit(f"error: prompt file not found: {prompt_src}")

    cfg_dict = json.loads(Path(find_file("configs/generator.json")).read_text())
    cfg_dict["gguf"] = False
    if "device" in cfg_dict:
        cfg_dict["device"] = "cpu"
    cfg = SpeechGeneratorConfig(**cfg_dict)
    gen = SpeechGenerator(cfg, compile=False)

    with tempfile.TemporaryDirectory(prefix="make_vxp_") as td:
        tmp_dir = Path(td)
        encoded_styles: list[tuple[str, np.ndarray]] = []
        primary_toks: np.ndarray | None = None
        spk_list: list[np.ndarray] = []

        if prompt_src is not None:
            p_wav = tmp_dir / "prompt.wav"
            prep_wav(prompt_src, p_wav, max_sec=max_sec, trim_silence=not args.no_trim)
            enc = gen.encode_prompt(p_wav)
            primary_toks = enc[0].squeeze(0).detach().cpu().numpy().astype(np.uint16)
            spk_list.append(enc[1].squeeze(0).detach().float().cpu().numpy().astype(np.float32))

        for s_idx, (st_name, st_path) in enumerate(style_pairs):
            sw = tmp_dir / f"style_{s_idx}_{st_name}.wav"
            prep_wav(st_path, sw, max_sec=max_sec, trim_silence=not args.no_trim)
            s_enc = gen.encode_prompt(sw)
            s_toks = s_enc[0].squeeze(0).detach().cpu().numpy().astype(np.uint16)
            s_spk = s_enc[1].squeeze(0).detach().float().cpu().numpy().astype(np.float32)
            encoded_styles.append((st_name, s_toks))
            spk_list.append(s_spk)

        for idx, extra in enumerate(args.spk_clips):
            ep = Path(extra).expanduser().resolve()
            if not ep.exists():
                print(f"warning: skipping missing spk clip {ep}")
                continue
            ew = tmp_dir / f"spk_{idx}.wav"
            prep_wav(ep, ew, max_sec=20.0, trim_silence=not args.no_trim)
            e_enc = gen.encode_prompt(ew)
            e_spk = e_enc[1].squeeze(0).detach().float().cpu().numpy().astype(np.float32)
            n = float(np.linalg.norm(e_spk))
            if n > 1e-8:
                spk_list.append(e_spk / n)

        if len(spk_list) > 1:
            normed = [v / max(float(np.linalg.norm(v)), 1e-8) for v in spk_list]
            spk = np.mean(normed, axis=0).astype(np.float32)
            print(f"Averaged shared speaker embedding across {len(spk_list)} clips.")
        else:
            spk = spk_list[0]

        out_dir = Path(args.out_dir).expanduser()
        if primary_toks is not None:
            save_vxp(out_dir / f"{args.name}.vxp", primary_toks, spk)
        for st_name, s_toks in encoded_styles:
            save_vxp(out_dir / f"{args.name}_{st_name}.vxp", s_toks, spk)
            if st_name == "neutral" and primary_toks is None:
                save_vxp(out_dir / f"{args.name}.vxp", s_toks, spk)


if __name__ == "__main__":
    main()
