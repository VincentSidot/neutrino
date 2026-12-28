#!/usr/bin/env python3
"""Offline least-squares fitter for live denoise linear latent-to-RGB maps (#171).

Generates a diverse set of calibration RGB images (synthetic color/skin/sky/
text/texture/lighting charts + real reference PNGs when present), reads the
corresponding Qwen-Image-2.1 (64-ch NHWC) and Flux.2 / Ideogram 4.6 (128-ch
NCHW = 32 x 2 x 2) VAE latents dumped on GPU, fits ridge-regularized least
squares maps producing 2x2 subpixels per latent cell (128x128 preview for a
1024x1024 image), and prints Zig constant tables for `src/image_gen/preview.zig`.

Usage:
    python3 tools/fit_preview_linear.py --prepare zig-out/preview_cal
    zig build test-image-gen-vae
    python3 tools/fit_preview_linear.py --fit zig-out/preview_cal
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REAL_CANDIDATES = [
    "zig-out/ref_ideogram46/e2e_1024.png",
    "zig-out/ref_ideogram46/http_t2i.png",
    "zig-out/ref_ideogram46/http_edit.png",
    "zig-out/ref_image21/cmp/comfy_out.png",
    "zig-out/ref_image21/cmp/neutrino_out.png",
]


def save_rgb_bin(path: Path, arr: np.ndarray) -> None:
    """Writes `[width: u32 LE][height: u32 LE][RGB u8 bytes]`."""
    h, w, c = arr.shape
    assert c == 3 and arr.dtype == np.uint8
    with path.open("wb") as f:
        f.write(struct.pack("<II", w, h))
        f.write(arr.tobytes())


def make_synthetic_images(size: int = 512) -> list[tuple[str, np.ndarray]]:
    """Builds 6 diverse 512x512 RGB calibration images covering gamut, edges, skin, sky & textures."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / float(size - 1)
    imgs: list[tuple[str, np.ndarray]] = []

    # 1. Full HSV color wheel + luminance ramp
    ang = np.arctan2(y - 0.5, x - 0.5)
    hue = (ang + np.pi) / (2.0 * np.pi)
    rad = np.clip(np.hypot(x - 0.5, y - 0.5) * 2.2, 0.0, 1.0)
    r = np.clip(np.abs(hue * 6.0 - 3.0) - 1.0, 0.0, 1.0)
    g = np.clip(2.0 - np.abs(hue * 6.0 - 2.0), 0.0, 1.0)
    b = np.clip(2.0 - np.abs(hue * 6.0 - 4.0), 0.0, 1.0)
    val = 0.15 + 0.85 * (1.0 - 0.5 * y)
    rgb1 = np.stack([1.0 - rad + rad * r, 1.0 - rad + rad * g, 1.0 - rad + rad * b], axis=-1) * val[..., None]
    imgs.append(("syn_gamut", np.clip(np.round(rgb1 * 255.0), 0, 255).astype(np.uint8)))

    # 2. Sky + water + foliage landscape gradients
    sky = np.stack([0.25 + 0.55 * y, 0.45 + 0.40 * y, 0.90 - 0.15 * y], axis=-1)
    water = np.stack([0.08 + 0.12 * np.sin(y * 80.0) ** 2, 0.28 + 0.20 * x, 0.55 + 0.25 * (1.0 - y)], axis=-1)
    foliage = np.stack([0.12 + 0.18 * np.sin(x * 45.0) * np.cos(y * 45.0), 0.42 + 0.20 * y, 0.14 + 0.08 * x], axis=-1)
    mask_water = (y > 0.55)[..., None]
    mask_hills = ((y > 0.42 + 0.08 * np.sin(x * 9.0)) & (y <= 0.55))[..., None]
    rgb2 = np.where(mask_water, water, np.where(mask_hills, foliage, sky))
    imgs.append(("syn_landscape", np.clip(np.round(rgb2 * 255.0), 0, 255).astype(np.uint8)))

    # 3. Skin-tone palette + portrait-like soft radial lighting
    rng = np.random.default_rng(171)
    tiles = np.zeros((size, size, 3), dtype=np.float32)
    skin_tones = [
        (0.95, 0.82, 0.72),
        (0.87, 0.68, 0.54),
        (0.76, 0.55, 0.40),
        (0.58, 0.39, 0.27),
        (0.38, 0.24, 0.16),
        (0.22, 0.14, 0.10),
        (0.92, 0.42, 0.38),
        (0.18, 0.22, 0.30),
    ]
    step = size // 4
    for gy in range(4):
        for gx in range(4):
            base = np.array(skin_tones[(gy * 4 + gx) % len(skin_tones)], dtype=np.float32)
            yy, xx = np.mgrid[0:step, 0:step].astype(np.float32) / float(step)
            shade = 0.55 + 0.55 * np.exp(-((xx - 0.4) ** 2 + (yy - 0.35) ** 2) * 3.0)
            tiles[gy * step : (gy + 1) * step, gx * step : (gx + 1) * step] = np.clip(base[None, None, :] * shade[..., None], 0.0, 1.0)
    imgs.append(("syn_skin", np.clip(np.round(tiles * 255.0), 0, 255).astype(np.uint8)))

    # 4. High-contrast text-like stripes, checkerboards, and sharp colored rectangles
    rgb4 = np.full((size, size, 3), 0.94, dtype=np.float32)
    cb = (((np.arange(size)[:, None] // 16) + (np.arange(size)[None, :] // 16)) % 2) == 0
    rgb4[: size // 2, : size // 2] = np.where(cb[: size // 2, : size // 2, None], 0.08, 0.95)
    for row in range(size // 2 + 16, size - 16, 24):
        rgb4[row : row + 8, 24 : size - 24] = np.array([0.06, 0.06, 0.08], dtype=np.float32)
    rgb4[32:160, size // 2 + 32 : size - 32] = np.array([0.88, 0.12, 0.14], dtype=np.float32)
    rgb4[180:240, size // 2 + 32 : size - 32] = np.array([0.10, 0.72, 0.24], dtype=np.float32)
    imgs.append(("syn_edges", np.clip(np.round(rgb4 * 255.0), 0, 255).astype(np.uint8)))

    # 5. Multi-frequency organic texture + pastel/neon blocks
    rgb5 = np.zeros((size, size, 3), dtype=np.float32)
    for ch in range(3):
        acc = np.full((size, size), 0.5, dtype=np.float32)
        for freq, amp in ((3.0, 0.25), (9.0, 0.15), (21.0, 0.10), (47.0, 0.06)):
            phx = float(rng.uniform(0, 6.28))
            phy = float(rng.uniform(0, 6.28))
            acc += amp * np.sin(x * freq * 6.28 + phx) * np.cos(y * freq * 6.28 + phy)
        rgb5[..., ch] = np.clip(acc, 0.0, 1.0)
    imgs.append(("syn_texture", np.clip(np.round(rgb5 * 255.0), 0, 255).astype(np.uint8)))

    # 6. Studio product lighting (metallic specular + dark matte background + warm/cool accents)
    dist = np.hypot((x - 0.5) * 1.4, (y - 0.5) * 1.4)
    bg = np.stack([0.08 + 0.12 * (1.0 - dist), 0.09 + 0.12 * (1.0 - dist), 0.13 + 0.18 * (1.0 - dist)], axis=-1)
    sphere = dist < 0.42
    nx = np.where(sphere, (x - 0.5) * 1.4 / 0.42, 0.0)
    ny = np.where(sphere, (y - 0.5) * 1.4 / 0.42, 0.0)
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
    diff = np.clip(nx * -0.4 + ny * -0.5 + nz * 0.76, 0.0, 1.0)
    spec = np.clip(nx * -0.25 + ny * -0.35 + nz * 0.90, 0.0, 1.0) ** 24
    obj = np.stack([0.90 * diff + spec, 0.55 * diff + 0.95 * spec, 0.18 * diff + 0.85 * spec], axis=-1)
    rgb6 = np.where(sphere[..., None], obj, bg)
    imgs.append(("syn_product", np.clip(np.round(rgb6 * 255.0), 0, 255).astype(np.uint8)))

    return imgs


def prepare(cal_dir: Path) -> None:
    in_dir = cal_dir / "inputs"
    pair_dir = cal_dir / "pairs"
    in_dir.mkdir(parents=True, exist_ok=True)
    pair_dir.mkdir(parents=True, exist_ok=True)

    names: list[str] = []
    for name, arr in make_synthetic_images(512):
        save_rgb_bin(in_dir / f"{name}.rgb", arr)
        names.append(name)

    for cand in REAL_CANDIDATES:
        p = Path(cand)
        if p.is_file():
            im = Image.open(p).convert("RGB")
            w, h = (im.width // 16) * 16, (im.height // 16) * 16
            if w >= 256 and h >= 256:
                im = im.crop((0, 0, w, h))
                name = f"real_{p.stem}"
                save_rgb_bin(in_dir / f"{name}.rgb", np.asarray(im, dtype=np.uint8))
                names.append(name)

    (in_dir / "manifest.txt").write_text("\n".join(names) + "\n")
    (cal_dir / "run_dump.flag").write_text("1\n")
    print(f"Prepared {len(names)} calibration image(s) in {in_dir}: {', '.join(names)}")


def solve_ridge(x_mat: np.ndarray, y_mat: np.ndarray, alpha: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Fits `Y ≈ X @ W^T + b` via ridge-regularized least squares."""
    n, d = x_mat.shape
    x_aug = np.concatenate([x_mat, np.ones((n, 1), dtype=np.float64)], axis=1)
    reg = np.eye(d + 1, dtype=np.float64) * alpha
    reg[d, d] = 0.0
    theta = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y_mat)
    w = theta[:d, :].T  # [out_dim, in_dim]
    b = theta[d, :]  # [out_dim]
    return w, b


def eval_psnr(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    p = np.clip(pred, 0.0, 1.0)
    mse = float(np.mean((p - target) ** 2))
    psnr = 10.0 * np.log10(1.0 / max(mse, 1e-12))
    ss_tot = float(np.sum((target - np.mean(target, axis=0)) ** 2))
    ss_res = float(np.sum((target - p) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return psnr, r2


def fit(cal_dir: Path) -> None:
    in_dir = cal_dir / "inputs"
    pair_dir = cal_dir / "pairs"
    manifest = [ln.strip() for ln in (in_dir / "manifest.txt").read_text().splitlines() if ln.strip()]

    q_xs, q_ys = [], []
    f_xs, f_ys = [], []

    for name in manifest:
        rgb_raw = (in_dir / f"{name}.rgb").read_bytes()
        w, h = struct.unpack("<II", rgb_raw[:8])
        rgb = np.frombuffer(rgb_raw[8:], dtype=np.uint8).reshape(h, w, 3).astype(np.float64) / 255.0
        hl, wl = h // 16, w // 16

        # Target 2x2 sub-cell RGB means: [hl, wl, 2, 2, 3]
        sub = rgb.reshape(hl, 2, 8, wl, 2, 8, 3).mean(axis=(2, 5))  # [hl, 2, wl, 2, 3]
        sub = sub.transpose(0, 2, 1, 3, 4)  # [hl, wl, 2, 2, 3]

        q_path = pair_dir / f"{name}_qwen.f32"
        if q_path.is_file():
            zq = np.fromfile(q_path, dtype=np.float32).reshape(hl * wl, 64).astype(np.float64)
            q_xs.append(zq)
            q_ys.append(sub.reshape(hl * wl, 12))

        f_path = pair_dir / f"{name}_flux2.f32"
        if f_path.is_file():
            # Full 128->12 linear map over Flux.2 NCHW [128, hl, wl] (+2.9 dB vs 32->3 sub-cell).
            zf = np.fromfile(f_path, dtype=np.float32).reshape(128, hl, wl).transpose(1, 2, 0).reshape(hl * wl, 128).astype(np.float64)
            f_xs.append(zf)
            f_ys.append(sub.reshape(hl * wl, 12))

    if not q_xs or not f_xs:
        sys.exit(f"Missing dumped latents in {pair_dir}; run `zig build test-image-gen-vae` first.")

    # Hold out the last real image (or last image) for unbiased validation PSNR.
    val_idx = len(q_xs) - 1
    q_x_tr = np.concatenate([x for i, x in enumerate(q_xs) if i != val_idx], axis=0)
    q_y_tr = np.concatenate([y for i, y in enumerate(q_ys) if i != val_idx], axis=0)
    q_w, q_b = solve_ridge(q_x_tr, q_y_tr, alpha=1e-2)
    q_tr_psnr, q_tr_r2 = eval_psnr(q_x_tr @ q_w.T + q_b, q_y_tr)
    q_va_psnr, q_va_r2 = eval_psnr(q_xs[val_idx] @ q_w.T + q_b, q_ys[val_idx])

    # Refit on all images for production table.
    q_w_all, q_b_all = solve_ridge(np.concatenate(q_xs, axis=0), np.concatenate(q_ys, axis=0), alpha=1e-2)

    f_x_tr = np.concatenate([x for i, x in enumerate(f_xs) if i != val_idx], axis=0)
    f_y_tr = np.concatenate([y for i, y in enumerate(f_ys) if i != val_idx], axis=0)
    f_w, f_b = solve_ridge(f_x_tr, f_y_tr, alpha=1e-2)
    f_tr_psnr, f_tr_r2 = eval_psnr(f_x_tr @ f_w.T + f_b, f_y_tr)
    f_va_psnr, f_va_r2 = eval_psnr(f_xs[val_idx] @ f_w.T + f_b, f_ys[val_idx])

    f_w_all, f_b_all = solve_ridge(np.concatenate(f_xs, axis=0), np.concatenate(f_ys, axis=0), alpha=1e-2)

    print(f"[Qwen-Image-2.1 64->12] train PSNR={q_tr_psnr:.2f} dB (R2={q_tr_r2:.4f}) | val({manifest[val_idx]}) PSNR={q_va_psnr:.2f} dB (R2={q_va_r2:.4f})")
    print(f"[Ideogram 4.6/Flux2 128->12] train PSNR={f_tr_psnr:.2f} dB (R2={f_tr_r2:.4f}) | val({manifest[val_idx]}) PSNR={f_va_psnr:.2f} dB (R2={f_va_r2:.4f})")

    out_zig = cal_dir / "preview_tables.zig"
    lines = [
        "//! Auto-generated by `tools/fit_preview_linear.py` (offline ridge OLS on real RTX 3090 VAEs, `#171`).",
        "",
        "/// Linear latent-to-2x2-RGB weights for Qwen-Image-2.1 (un-normalized 64-ch NHWC -> 4xRGB in [0, 1]).",
        "pub const qwen21_w: [12][64]f32 = .{",
    ]
    for row in q_w_all:
        vals = ", ".join(f"{v:.6f}" for v in row)
        lines.append(f"    .{{ {vals} }},")
    lines.append("};")
    lines.append("/// Linear bias for Qwen-Image-2.1 2x2-RGB preview.")
    lines.append("pub const qwen21_b: [12]f32 = .{ " + ", ".join(f"{v:.6f}" for v in q_b_all) + " };")
    lines.append("")
    lines.append("/// Linear latent-to-2x2-RGB weights for Flux.2 / Ideogram 4.6 (un-normalized 128-ch NCHW -> 4xRGB in [0, 1]).")
    lines.append("pub const flux2_w: [12][128]f32 = .{")
    for row in f_w_all:
        vals = ", ".join(f"{v:.6f}" for v in row)
        lines.append(f"    .{{ {vals} }},")
    lines.append("};")
    lines.append("/// Linear bias for Flux.2 / Ideogram 4.6 2x2-RGB preview.")
    lines.append("pub const flux2_b: [12]f32 = .{ " + ", ".join(f"{v:.6f}" for v in f_b_all) + " };")
    out_zig.write_text("\n".join(lines) + "\n")
    print(f"Wrote Zig coefficient tables to {out_zig}")

    flag = cal_dir / "run_dump.flag"
    if flag.exists():
        os.unlink(flag)


def main() -> int:
    ap = argparse.ArgumentParser(description="Fit linear latent-to-RGB preview maps for Qwen-Image-2.1 and Flux.2 VAEs.")
    ap.add_argument("--prepare", type=Path, help="Generate calibration RGB binaries in <dir>/inputs/")
    ap.add_argument("--fit", type=Path, help="Fit OLS weights from dumped pairs in <dir>/pairs/")
    args = ap.parse_args()
    if args.prepare:
        prepare(args.prepare)
    elif args.fit:
        fit(args.fit)
    else:
        ap.print_help()
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
