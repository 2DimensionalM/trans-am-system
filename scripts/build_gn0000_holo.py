#!/usr/bin/env python3
"""Offline visual asset pipeline for Trans-AM System (GN-0000 00 Gundam V2).

Processes the three master artworks into compact, 100% offline web assets:
  1. dist/assets/transam-logo.png      - Clean alpha-extracted Trans-AM 00 blade logo (zero black halo)
  2. dist/assets/cosmos-milkyway.webp  - Optimized deep-space Milky Way astrophotography backdrop
  3. dist/assets/gn0000-holo.png       - RGB: clean GN-0000 wireframe hologram; A: smooth 3D anatomical depth map
  4. dist/assets/gn0000-holo.bin       - Binary 3D edge segments + 38,000 3D living holographic particles

Uses only Pillow + NumPy (no runtime network dependencies).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import numpy as np
from PIL import Image, ImageFilter


ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "dist" / "assets"

DEFAULT_SOURCES = {
    "logo": Path(
        "/Users/2dimensionalm/Library/Application Support/orca/agy-sessions/"
        "30b3be93234cc3a3ebbdf4391b2f47d8/brain/6176ac77-1065-4cf7-b33a-d256614c10e1/"
        "trans_am_00_logo_1797814020727.jpg"
    ),
    "cosmos": Path(
        "/Users/2dimensionalm/Library/Application Support/orca/agy-sessions/"
        "30b3be93234cc3a3ebbdf4391b2f47d8/brain/6176ac77-1065-4cf7-b33a-d256614c10e1/"
        "milky_way_astrophotography_backdrop_1797814001169.jpg"
    ),
    "gundam": Path(
        "/Users/2dimensionalm/Library/Application Support/orca/agy-sessions/"
        "30b3be93234cc3a3ebbdf4391b2f47d8/brain/6176ac77-1065-4cf7-b33a-d256614c10e1/"
        "oo_gundam_trans_am_holo_v2_1797814044552.jpg"
    ),
}


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_logo(src: Path, dst: Path) -> None:
    """Tight-crop and un-premultiply luminous pink logo off pure black with zero dark fringe."""
    img = Image.open(src).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0

    # Max-channel energy detects both solid metallic strokes and outer pink aura.
    energy = arr.max(axis=2)
    mask = energy > 0.045
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise RuntimeError(f"Logo source appears empty: {src}")

    pad = 26
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(arr.shape[1], int(xs.max()) + pad)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(arr.shape[0], int(ys.max()) + pad)
    crop = arr[y0:y1, x0:x1]

    # Clean black floor suppression (removes JPEG compression noise in pure black)
    crop = np.clip((crop - 0.032) / (1.0 - 0.032), 0.0, 1.0)
    max_c = crop.max(axis=2)

    # Pure luminous alpha: solid metallic strokes reach alpha=1.0; outer aura feathers purely pink
    core_alpha = smoothstep(0.11, 0.32, max_c)
    glow_alpha = np.power(np.clip((max_c - 0.025) / 0.38, 0.0, 1.0), 1.35) * 0.72
    alpha = np.clip(np.maximum(core_alpha, glow_alpha), 0.0, 1.0)
    alpha[max_c < 0.028] = 0.0

    # Exact un-premultiplication against pure black so glow edges stay vivid rose-pink (zero gray fringe)
    safe_a = np.maximum(alpha[..., None], 1e-4)
    rgb = np.clip(crop / safe_a, 0.0, 1.0)
    # In the very softest outer aura, enforce pure Trans-AM pink chromaticity
    aura_t = smoothstep(0.02, 0.35, alpha)[..., None]
    pink_aura = np.array([1.0, 0.36, 0.68], dtype=np.float32)[None, None, :]
    rgb = rgb * aura_t + pink_aura * (1.0 - aura_t)
    rgb[alpha <= 0.0] = 0.0

    # Slight vibrancy lift for translucent glass/cosmos compositing
    rgba = np.dstack([rgb, alpha])
    out_img = Image.fromarray((rgba * 255.0 + 0.5).astype(np.uint8), mode="RGBA")

    # Resize to crisp 2x-retina web width (~960px wide) preserving aspect ratio
    target_w = 960
    if out_img.width > target_w:
        target_h = max(1, round(out_img.height * (target_w / out_img.width)))
        out_img = out_img.resize((target_w, target_h), Image.Resampling.LANCZOS)

    out_img.save(dst, format="PNG", optimize=True)
    print(f"[logo]   {dst.relative_to(ROOT)} ({out_img.width}x{out_img.height}, {dst.stat().st_size:,} B)")


def build_cosmos(src: Path, dst: Path) -> None:
    """Optimize astrophotography Milky Way backdrop to crisp offline WebP."""
    img = Image.open(src).convert("RGB")
    target_w = 1920
    if img.width > target_w:
        target_h = max(1, round(img.height * (target_w / img.width)))
        img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
    img.save(dst, format="WEBP", quality=90, method=6)
    print(f"[cosmos] {dst.relative_to(ROOT)} ({img.width}x{img.height}, {dst.stat().st_size:,} B)")


def _compute_distance_inside(binary_mask: np.ndarray, iterations: int = 28) -> np.ndarray:
    """Fast vectorized chamfer distance transform inside a binary mask (pure NumPy)."""
    h, w = binary_mask.shape
    dist = np.where(binary_mask, 1e4, 0.0).astype(np.float32)
    # Border pixels are exterior
    dist[0, :] = 0.0
    dist[-1, :] = 0.0
    dist[:, 0] = 0.0
    dist[:, -1] = 0.0

    # Iterative local relaxation (fast & smooth enough for 3D relief depth)
    for _ in range(iterations):
        up = np.pad(dist[:-1, :], ((1, 0), (0, 0)), constant_values=0.0) + 1.0
        dn = np.pad(dist[1:, :], ((0, 1), (0, 0)), constant_values=0.0) + 1.0
        lt = np.pad(dist[:, :-1], ((0, 0), (1, 0)), constant_values=0.0) + 1.0
        rt = np.pad(dist[:, 1:], ((0, 0), (0, 1)), constant_values=0.0) + 1.0
        ul = np.pad(dist[:-1, :-1], ((1, 0), (1, 0)), constant_values=0.0) + 1.414
        ur = np.pad(dist[:-1, 1:], ((1, 0), (0, 1)), constant_values=0.0) + 1.414
        dl = np.pad(dist[1:, :-1], ((0, 1), (1, 0)), constant_values=0.0) + 1.414
        dr = np.pad(dist[1:, 1:], ((0, 1), (0, 1)), constant_values=0.0) + 1.414
        dist = np.minimum(dist, np.minimum(np.minimum(up, dn), np.minimum(lt, rt)))
        dist = np.minimum(dist, np.minimum(np.minimum(ul, ur), np.minimum(dl, dr)))
        dist = np.where(binary_mask, dist, 0.0)
    return dist


def _gaussian_bump(uu: np.ndarray, vv: np.ndarray, cx: float, cy: float, rx: float, ry: float, amp: float) -> np.ndarray:
    d2 = ((uu - cx) / rx) ** 2 + ((vv - cy) / ry) ** 2
    return amp * np.exp(-0.5 * d2)


def build_gundam_assets(src: Path, tex_dst: Path, bin_dst: Path) -> None:
    """Generate clean RGBA hologram+depth texture AND 38,000-point 3D particle/line binary."""
    img = Image.open(src).convert("RGB")
    # Standardize to high-crispness 3:4 portrait texture (768 x 1024)
    w, h = 768, 1024
    img = img.resize((w, h), Image.Resampling.LANCZOS)
    rgb = np.asarray(img, dtype=np.float32) / 255.0

    # Clean pure-black floor so additive/screen blending in WebGL2 has zero dark box
    rgb_clean = np.clip((rgb - 0.022) / (1.0 - 0.022), 0.0, 1.0)
    lum = 0.299 * rgb_clean[:, :, 0] + 0.587 * rgb_clean[:, :, 1] + 0.114 * rgb_clean[:, :, 2]
    max_c = rgb_clean.max(axis=2)

    # 1. Silhouette mask (morphologically filled with Pillow Min/MaxFilter)
    mask_u8 = ((max_c > 0.065).astype(np.uint8)) * 255
    mask_img = Image.fromarray(mask_u8, mode="L")
    # Close interior wireframe gaps so depth map spans the whole hollow armor shell smoothly
    mask_closed = mask_img.filter(ImageFilter.MaxFilter(11)).filter(ImageFilter.MinFilter(9))
    mask_closed = mask_closed.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.MinFilter(7))
    silhouette = np.asarray(mask_closed, dtype=np.float32) > 127.0

    # 2. Compute smooth interior convexity from distance transform on 1/2-res grid
    small_mask = np.asarray(
        mask_closed.resize((w // 2, h // 2), Image.Resampling.BILINEAR), dtype=np.float32
    ) > 127.0
    dist_small = _compute_distance_inside(small_mask, iterations=34)
    dist_norm = np.clip(dist_small / max(float(dist_small.max()) * 0.62, 1.0), 0.0, 1.0)
    dist_convex = np.sqrt(dist_norm)
    dist_img = Image.fromarray((dist_convex * 255.0).astype(np.uint8), mode="L").resize(
        (w, h), Image.Resampling.BILINEAR
    )
    convex = np.asarray(dist_img, dtype=np.float32) / 255.0

    # 3. Anatomical 3D depth zones aligned to GN-0000 3/4 heroic stance in oo_gundam_trans_am_holo_v2:
    #    u in [0..1] left->right, v in [0..1] top->bottom
    u = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]

    # Base 3/4 perspective slant (viewer's right side of suit is closer to camera)
    depth_base = 0.28 + 0.18 * u + 0.34 * convex

    # Sculptural anatomical peaks (Twin GN Drives, Head/Face Mask, Chest Condenser, Arms/Fists, Legs)
    depth_anat = np.zeros((h, w), dtype=np.float32)
    # Head & face mask (crisp forward projection)
    depth_anat += _gaussian_bump(u, v, 0.445, 0.138, 0.075, 0.068, 0.28)
    # Chest GN Condenser & torso prow
    depth_anat += _gaussian_bump(u, v, 0.425, 0.245, 0.095, 0.085, 0.34)
    # Foreground left-shoulder (viewer's right) massive GN Drive cone
    depth_anat += _gaussian_bump(u, v, 0.745, 0.158, 0.125, 0.090, 0.38)
    # Background right-shoulder (viewer's left) GN Drive cone
    depth_anat += _gaussian_bump(u, v, 0.220, 0.205, 0.105, 0.085, 0.14)
    # Foreground arm + clenched fist (viewer's right)
    depth_anat += _gaussian_bump(u, v, 0.655, 0.375, 0.085, 0.120, 0.24)
    # Background arm + clenched fist (viewer's left)
    depth_anat += _gaussian_bump(u, v, 0.255, 0.385, 0.075, 0.110, 0.12)
    # Foreground stepping leg + knee condenser (viewer's right)
    depth_anat += _gaussian_bump(u, v, 0.605, 0.675, 0.110, 0.210, 0.24)
    # Trailing leg (viewer's left)
    depth_anat += _gaussian_bump(u, v, 0.345, 0.640, 0.105, 0.200, 0.08)

    depth_field = np.clip((depth_base + depth_anat) * (0.25 + 0.75 * silhouette.astype(np.float32)), 0.0, 1.0)
    # Smooth depth map so 3D parallax warping in WebGL2 has zero discontinuities
    depth_img = Image.fromarray((depth_field * 255.0).astype(np.uint8), mode="L")
    depth_img = depth_img.filter(ImageFilter.GaussianBlur(radius=9.5))
    depth_smooth = np.asarray(depth_img, dtype=np.float32) / 255.0

    # Pack RGB = crisp cleaned hologram, A = smooth 3D depth relief
    rgba = np.dstack([rgb_clean, depth_smooth])
    tex_img = Image.fromarray((np.clip(rgba, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="RGBA")
    tex_img.save(tex_dst, format="PNG", optimize=True)
    print(f"[holo-tex] {tex_dst.relative_to(ROOT)} ({w}x{h}, {tex_dst.stat().st_size:,} B)")

    # -------------------------------------------------------------------------
    # 4. Extract 3D Living Particle Cloud (~38,000 pts) + Edge Segments (~6,000+ verts)
    # -------------------------------------------------------------------------
    # Compute spatial gradient (Sobel magnitude) to pinpoint razor-sharp panel lines, face, eyes, hands
    gx = np.zeros_like(lum)
    gy = np.zeros_like(lum)
    gx[:, 1:-1] = (lum[:, 2:] - lum[:, :-2]) * 0.5
    gy[1:-1, :] = (lum[2:, :] - lum[:-2, :]) * 0.5
    grad = np.hypot(gx, gy)
    grad_norm = np.clip(grad / max(float(np.percentile(grad, 99.5)), 1e-4), 0.0, 1.0)

    # Normal estimation from depth map gradients
    dzx = np.zeros_like(depth_smooth)
    dzy = np.zeros_like(depth_smooth)
    dzx[:, 1:-1] = (depth_smooth[:, 2:] - depth_smooth[:, :-2]) * 18.0
    dzy[1:-1, :] = (depth_smooth[2:, :] - depth_smooth[:-2, :]) * 18.0

    # Define anatomical zone map matching our WebGL2 shaders:
    #   4 = Twin GN Drives & particle vents (emits living drifting GN streams!)
    #   3 = Eyes + Chest GN Condenser + Forearm/Knee GN Condensers (radiant white-pink hot cores)
    #   2 = Head/Face/V-fins + Hands/Fists + High-contrast armor feature edges
    #   1 = Armor contour shell
    zone_map = np.ones((h, w), dtype=np.uint8)
    zone_map[grad_norm > 0.24] = 2

    # Head & face + clenched fists -> boost detail priority (zone 2)
    is_head = ((u - 0.445) / 0.115) ** 2 + ((v - 0.130) / 0.088) ** 2 <= 1.0
    is_fist_l = ((u - 0.228) / 0.068) ** 2 + ((v - 0.445) / 0.055) ** 2 <= 1.0
    is_fist_r = ((u - 0.635) / 0.072) ** 2 + ((v - 0.445) / 0.055) ** 2 <= 1.0
    zone_map[is_head | is_fist_l | is_fist_r] = 2

    # Glowing eyes + Chest GN Condenser + Forearm/Knee Condensers -> zone 3
    is_eyes = ((u - 0.448) / 0.036) ** 2 + ((v - 0.146) / 0.018) ** 2 <= 1.0
    is_chest_core = ((u - 0.422) / 0.048) ** 2 + ((v - 0.245) / 0.042) ** 2 <= 1.0
    is_arm_cond_r = ((u - 0.692) / 0.030) ** 2 + ((v - 0.376) / 0.030) ** 2 <= 1.0
    is_knee_cond_l = ((u - 0.365) / 0.050) ** 2 + ((v - 0.618) / 0.045) ** 2 <= 1.0
    zone_map[(is_eyes | is_chest_core | is_arm_cond_r | is_knee_cond_l) & (max_c > 0.45)] = 3

    # Twin GN Drive cones & shoulder emitters -> zone 4
    is_drive_r = ((u - 0.780) / 0.135) ** 2 + ((v - 0.148) / 0.092) ** 2 <= 1.0
    is_drive_l = ((u - 0.175) / 0.095) ** 2 + ((v - 0.195) / 0.075) ** 2 <= 1.0
    zone_map[(is_drive_r | is_drive_l) & (max_c > 0.14)] = 4

    # Importance-weighted sampling probability for 38,000 3D living particles
    # Heavily favors crisp edges, glowing eyes/condensers, hands, and Twin GN Drives!
    prob = np.power(np.clip(max_c, 0.0, 1.0), 1.35) * (0.35 + 1.45 * grad_norm)
    prob *= np.where(is_head, 2.35, 1.0)
    prob *= np.where(is_fist_l | is_fist_r, 1.95, 1.0)
    prob *= np.where(zone_map == 4, 1.85, 1.0)
    prob *= np.where(zone_map == 3, 2.15, 1.0)
    prob[max_c < 0.07] = 0.0

    flat_prob = prob.ravel().astype(np.float64)
    total_p = flat_prob.sum()
    if total_p <= 0:
        raise RuntimeError("No holographic pixels detected for particle extraction.")
    flat_prob /= total_p

    rng = np.random.default_rng(200700)
    target_points = 38000
    chosen = rng.choice(h * w, size=target_points, replace=True, p=flat_prob)
    py = chosen // w
    px = chosen % w

    # Subpixel jitter for silky anti-aliased particle distribution
    fx = (px + rng.uniform(-0.45, 0.45, size=target_points)) / float(w)
    fy = (py + rng.uniform(-0.45, 0.45, size=target_points)) / float(h)

    # Coordinate space matches a 3:4 centered holographic plane:
    #   x in [-0.75, +0.75], y in [-1.0, +1.0], z in [-0.26, +0.26]
    aspect = float(w) / float(h)  # 0.75
    x3 = (fx - 0.5) * 2.0 * aspect
    y3 = (0.5 - fy) * 2.0
    d_val = depth_smooth[py, px]
    # Add subtle front/back hollow shell scatter so particles have true volumetric depth
    shell_offset = rng.normal(0.0, 0.014, size=target_points)
    z3 = (d_val - 0.45) * 0.46 + shell_offset

    # Surface normals
    nx = -dzx[py, px]
    ny = dzy[py, px]
    nz = np.ones_like(nx)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nx /= nlen
    ny /= nlen
    nz /= nlen

    p_zone = zone_map[py, px]
    p_weight = np.clip(0.32 + 0.68 * max_c[py, px], 0.15, 1.0)
    p_seed = rng.uniform(0.0, 1.0, size=target_points)

    # Extract crisp 3D wireframe edge segments along local gradient ridges (for crisp gl.LINES accent layer)
    # Sample ~4,500 short tangent segments along strong edges -> 9,000 line vertices
    edge_score = grad_norm * np.clip(max_c * 1.4, 0.0, 1.0)
    edge_score[grad_norm < 0.22] = 0.0
    edge_score[max_c < 0.18] = 0.0
    eflat = edge_score.ravel().astype(np.float64)
    eflat /= eflat.sum()
    n_segs = 4600
    echosen = rng.choice(h * w, size=n_segs, replace=False, p=eflat)
    ey = echosen // w
    ex = echosen % w

    # Tangent direction perpendicular to image gradient (gx, gy)
    egx = gx[ey, ex]
    egy = gy[ey, ex]
    elen = np.hypot(egx, egy) + 1e-6
    tx = -egy / elen
    ty = egx / elen
    seg_len = rng.uniform(3.2, 7.8, size=n_segs)

    x1 = ((ex - tx * seg_len * 0.5) / float(w) - 0.5) * 2.0 * aspect
    y1 = (0.5 - (ey - ty * seg_len * 0.5) / float(h)) * 2.0
    x2 = ((ex + tx * seg_len * 0.5) / float(w) - 0.5) * 2.0 * aspect
    y2 = (0.5 - (ey + ty * seg_len * 0.5) / float(h)) * 2.0
    ez = (depth_smooth[ey, ex] - 0.45) * 0.46
    ezone = zone_map[ey, ex]
    eweight = np.clip(0.35 + 0.65 * max_c[ey, ex], 0.2, 1.0)

    # Interleave segment endpoints
    lx = np.empty(n_segs * 2, dtype=np.float32)
    ly = np.empty(n_segs * 2, dtype=np.float32)
    lz = np.empty(n_segs * 2, dtype=np.float32)
    lz_zone = np.empty(n_segs * 2, dtype=np.uint8)
    lw = np.empty(n_segs * 2, dtype=np.float32)
    lx[0::2], lx[1::2] = x1, x2
    ly[0::2], ly[1::2] = y1, y2
    lz[0::2], lz[1::2] = ez, ez
    lz_zone[0::2], lz_zone[1::2] = ezone, ezone
    lw[0::2], lw[1::2] = eweight, eweight

    # Pack into compact GN00 v1 binary (32-byte header + lines[8B] + points[12B])
    sx = float(max(np.abs(x3).max(), np.abs(lx).max(), 0.5)) * 1.02
    sy = float(max(np.abs(y3).max(), np.abs(ly).max(), 0.8)) * 1.02
    sz = float(max(np.abs(z3).max(), np.abs(lz).max(), 0.25)) * 1.02

    line_verts = n_segs * 2
    header = struct.pack("<4sIIIfffI", b"GN00", 1, line_verts, target_points, sx, sy, sz, 0)

    line_dtype = np.dtype([
        ("x", "<i2"), ("y", "<i2"), ("z", "<i2"),
        ("zone", "u1"), ("weight", "u1"),
    ])
    line_arr = np.empty(line_verts, dtype=line_dtype)
    line_arr["x"] = np.clip(np.round(lx / sx * 32767.0), -32767, 32767).astype("<i2")
    line_arr["y"] = np.clip(np.round(ly / sy * 32767.0), -32767, 32767).astype("<i2")
    line_arr["z"] = np.clip(np.round(lz / sz * 32767.0), -32767, 32767).astype("<i2")
    line_arr["zone"] = lz_zone
    line_arr["weight"] = np.clip(np.round(lw * 255.0), 0, 255).astype("u1")

    pt_dtype = np.dtype([
        ("x", "<i2"), ("y", "<i2"), ("z", "<i2"),
        ("nx", "i1"), ("ny", "i1"), ("nz", "i1"),
        ("zone", "u1"), ("weight", "u1"), ("seed", "u1"),
    ])
    pt_arr = np.empty(target_points, dtype=pt_dtype)
    pt_arr["x"] = np.clip(np.round(x3 / sx * 32767.0), -32767, 32767).astype("<i2")
    pt_arr["y"] = np.clip(np.round(y3 / sy * 32767.0), -32767, 32767).astype("<i2")
    pt_arr["z"] = np.clip(np.round(z3 / sz * 32767.0), -32767, 32767).astype("<i2")
    pt_arr["nx"] = np.clip(np.round(nx * 127.0), -127, 127).astype("i1")
    pt_arr["ny"] = np.clip(np.round(ny * 127.0), -127, 127).astype("i1")
    pt_arr["nz"] = np.clip(np.round(nz * 127.0), -127, 127).astype("i1")
    pt_arr["zone"] = p_zone
    pt_arr["weight"] = np.clip(np.round(p_weight * 255.0), 0, 255).astype("u1")
    pt_arr["seed"] = np.clip(np.round(p_seed * 255.0), 0, 255).astype("u1")

    bin_dst.write_bytes(header + line_arr.tobytes() + pt_arr.tobytes())
    print(
        f"[holo-bin] {bin_dst.relative_to(ROOT)} "
        f"({line_verts:,} line verts, {target_points:,} 3D pts, {bin_dst.stat().st_size:,} B)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build offline Trans-AM visual & GN-0000 hologram assets.")
    parser.add_argument("--logo", type=Path, default=DEFAULT_SOURCES["logo"])
    parser.add_argument("--cosmos", type=Path, default=DEFAULT_SOURCES["cosmos"])
    parser.add_argument("--gundam", type=Path, default=DEFAULT_SOURCES["gundam"])
    args = parser.parse_args()

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    build_logo(args.logo, ASSETS_DIR / "transam-logo.png")
    build_cosmos(args.cosmos, ASSETS_DIR / "cosmos-milkyway.webp")
    build_gundam_assets(args.gundam, ASSETS_DIR / "gn0000-holo.png", ASSETS_DIR / "gn0000-holo.bin")


if __name__ == "__main__":
    main()
