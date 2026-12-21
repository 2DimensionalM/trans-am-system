#!/usr/bin/env python3
"""Offline visual asset pipeline for Trans-AM System (True 3D GN-0000 00 Gundam + Armored Crest).

Produces compact, 100% offline web assets:
  1. dist/assets/cb-crest.png          - Clean alpha-extracted titanium Celestial Being crest (zero black halo)
  2. dist/favicon.ico                  - Unified multi-size favicon (16/32/48px) from the exact same crest
  3. dist/assets/favicon-32.png        - Unified 32x32 PNG favicon
  4. dist/assets/favicon-192.png       - Unified 192x192 PNG icon
  5. dist/assets/apple-touch-icon.png  - Unified 180x180 Apple touch icon
  6. dist/assets/gn0000-holo.bin       - GN00 v2 true rigid-body 3D mesh + 3D crease wireframe + 48,000 hi-res 3D particles
  7. (Optional --all) dist/assets/transam-logo.png & dist/assets/cosmos-milkyway.webp

Uses only Pillow + NumPy (zero runtime network dependencies).
"""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import struct
import numpy as np
from PIL import Image, ImageFilter


ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "dist"
ASSETS_DIR = DIST_DIR / "assets"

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
    "crest": Path(
        "/Users/2dimensionalm/Library/Application Support/orca/agy-sessions/"
        "30b3be93234cc3a3ebbdf4391b2f47d8/brain/6176ac77-1065-4cf7-b33a-d256614c10e1/"
        "celestial_being_trans_am_crest_v2_1797815185520.jpg"
    ),
    "mesh": Path(
        "/Users/2dimensionalm/Library/Application Support/orca/agy-sessions/"
        "ae1ab177ab1b78cd6766ba6a9e28a6af/brain/a8533528-10e6-4836-be90-e754e003cee3/"
        "scratch/gn0000_hunyuan.glb"
    ),
}


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# =============================================================================
# 1. Armored Titanium Celestial Being Crest + Unified Favicon Suite
# =============================================================================
def extract_crest_rgba(src: Path) -> Image.Image:
    """Remove pure-black exterior & enclosed gaps while keeping 100% opaque gunmetal titanium armor."""
    img = Image.open(src).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    max_c = arr.max(axis=2)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    is_black = (max_c < 0.055) & (lum < 0.045)
    core = max_c > 0.115
    core_img = Image.fromarray((core.astype(np.uint8)) * 255, mode="L")
    core_closed = core_img.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    core_mask = np.asarray(core_closed, dtype=np.float32) / 255.0

    rim_alpha = smoothstep(0.032, 0.135, max_c)
    alpha = np.maximum(core_mask, rim_alpha)
    alpha[is_black] = 0.0

    alpha_img = Image.fromarray((alpha * 255.0 + 0.5).astype(np.uint8), mode="L")
    alpha_smooth = np.asarray(alpha_img.filter(ImageFilter.GaussianBlur(radius=0.55)), dtype=np.float32) / 255.0
    alpha = np.where(core_mask > 0.9, 1.0, np.minimum(alpha, alpha_smooth * 1.15))
    alpha = np.clip(alpha, 0.0, 1.0)
    alpha[max_c < 0.030] = 0.0

    # Un-premultiply ONLY semi-transparent rim pixels so edges glow crisp Trans-AM pink with zero black fringe
    rgb = arr.copy()
    edge_mask = (alpha > 0.01) & (alpha < 0.98)
    safe_a = np.maximum(alpha[edge_mask], 0.08)[:, None]
    unpre = np.clip(rgb[edge_mask] / safe_a, 0.0, 1.0)
    blend_t = np.clip((0.98 - alpha[edge_mask]) / 0.65, 0.0, 1.0)[:, None]
    rgb[edge_mask] = rgb[edge_mask] * (1.0 - blend_t) + unpre * blend_t
    rgb[alpha <= 0.0] = 0.0

    ys, xs = np.nonzero(alpha > 0.04)
    if len(xs) == 0:
        raise RuntimeError(f"Crest source appears empty: {src}")
    pad = 12
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    side = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    sx0 = max(0, min(w - side, cx - side // 2))
    sy0 = max(0, min(h - side, cy - side // 2))
    sx1 = min(w, sx0 + side)
    sy1 = min(h, sy0 + side)

    rgba = np.dstack([rgb[sy0:sy1, sx0:sx1], alpha[sy0:sy1, sx0:sx1]])
    return Image.fromarray((np.clip(rgba, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="RGBA")


def build_favicon_plate(crest_rgba: Image.Image, size: int = 512, fg_ratio: float = 0.90) -> Image.Image:
    """Place the exact armored crest on a deep obsidian micro-glow squircle plate for sharp icons at all sizes."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = (x / (size - 1)) * 2.0 - 1.0
    ny = (y / (size - 1)) * 2.0 - 1.0
    r2 = nx * nx + ny * ny

    # Deep obsidian plate + subtle Trans-AM rose inner halo behind the crest
    bg_r = np.clip(0.036 + 0.27 * np.exp(-r2 * 2.1), 0.0, 1.0)
    bg_g = np.clip(0.020 + 0.052 * np.exp(-r2 * 2.5), 0.0, 1.0)
    bg_b = np.clip(0.062 + 0.165 * np.exp(-r2 * 2.1), 0.0, 1.0)

    rx = np.maximum(np.abs(nx) - 0.72, 0.0)
    ry = np.maximum(np.abs(ny) - 0.72, 0.0)
    sdf = np.hypot(rx, ry) - 0.26
    plate_a = np.clip(0.5 - sdf * (size * 0.24), 0.0, 1.0)

    # Crisp luminous rose-pink hairline frame
    rim = np.exp(-((sdf + 0.022) / 0.017) ** 2) * 0.68
    bg_r = np.clip(bg_r + rim * 1.00, 0.0, 1.0)
    bg_g = np.clip(bg_g + rim * 0.36, 0.0, 1.0)
    bg_b = np.clip(bg_b + rim * 0.72, 0.0, 1.0)

    plate = Image.fromarray(
        (np.dstack([bg_r, bg_g, bg_b, plate_a]) * 255.0 + 0.5).astype(np.uint8),
        mode="RGBA",
    )

    fg_size = int(round(size * fg_ratio))
    fg = crest_rgba.resize((fg_size, fg_size), Image.Resampling.LANCZOS)
    glow = fg.filter(ImageFilter.GaussianBlur(radius=max(1.0, size * 0.016)))
    off = (size - fg_size) // 2
    plate.alpha_composite(glow, (off, off))
    plate.alpha_composite(fg, (off, off))
    return plate


def build_crest_and_favicons(src: Path) -> None:
    crest_full = extract_crest_rgba(src)

    # Web UI crest (512x512 crisp retina transparent PNG)
    crest_web = crest_full.resize((512, 512), Image.Resampling.LANCZOS)
    crest_dst = ASSETS_DIR / "cb-crest.png"
    crest_web.save(crest_dst, format="PNG", optimize=True)
    print(f"[crest]  {crest_dst.relative_to(ROOT)} (512x512, {crest_dst.stat().st_size:,} B)")

    # High-res master badge for 180/192px & crisp larger-fill badge for small 16/32/48px favicons
    badge_large = build_favicon_plate(crest_full, size=512, fg_ratio=0.90)
    badge_small = build_favicon_plate(crest_full, size=512, fg_ratio=0.94)

    fav192 = badge_large.resize((192, 192), Image.Resampling.LANCZOS)
    fav192_dst = ASSETS_DIR / "favicon-192.png"
    fav192.save(fav192_dst, format="PNG", optimize=True)

    # Apple touch icon should be opaque dark obsidian (iOS fills alpha with black otherwise)
    apple_bg = Image.new("RGBA", (512, 512), (9, 5, 16, 255))
    apple_bg.alpha_composite(badge_large)
    apple180 = apple_bg.convert("RGB").resize((180, 180), Image.Resampling.LANCZOS)
    apple_dst = ASSETS_DIR / "apple-touch-icon.png"
    apple180.save(apple_dst, format="PNG", optimize=True)

    # Crisp 48, 32, 16 sizes with subtle sharpening so bookmark & tab icons stay ultra-legible
    fav48 = badge_small.resize((48, 48), Image.Resampling.LANCZOS).filter(
        ImageFilter.UnsharpMask(radius=0.7, percent=85, threshold=2)
    )
    fav32 = badge_small.resize((32, 32), Image.Resampling.LANCZOS).filter(
        ImageFilter.UnsharpMask(radius=0.6, percent=95, threshold=2)
    )
    fav16 = badge_small.resize((16, 16), Image.Resampling.LANCZOS).filter(
        ImageFilter.UnsharpMask(radius=0.5, percent=110, threshold=2)
    )

    fav32_dst = ASSETS_DIR / "favicon-32.png"
    fav32.save(fav32_dst, format="PNG", optimize=True)

    ico_dst = DIST_DIR / "favicon.ico"
    fav48.save(ico_dst, format="ICO", sizes=[(16, 16), (32, 32), (48, 48)], append_images=[fav32, fav16])
    print(
        f"[icons]  {ico_dst.relative_to(ROOT)} ({ico_dst.stat().st_size:,} B), "
        f"favicon-32 ({fav32_dst.stat().st_size:,} B), "
        f"favicon-192 ({fav192_dst.stat().st_size:,} B), "
        f"apple-touch-icon ({apple_dst.stat().st_size:,} B)"
    )


# =============================================================================
# 2. Optional Logo & Milky Way Cosmos Builders (Preserved from main)
# =============================================================================
def build_logo(src: Path, dst: Path) -> None:
    img = Image.open(src).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    energy = arr.max(axis=2)
    ys, xs = np.nonzero(energy > 0.045)
    pad = 26
    x0, x1 = max(0, int(xs.min()) - pad), min(arr.shape[1], int(xs.max()) + pad)
    y0, y1 = max(0, int(ys.min()) - pad), min(arr.shape[0], int(ys.max()) + pad)
    crop = np.clip((arr[y0:y1, x0:x1] - 0.032) / (1.0 - 0.032), 0.0, 1.0)
    max_c = crop.max(axis=2)
    core_alpha = smoothstep(0.11, 0.32, max_c)
    glow_alpha = np.power(np.clip((max_c - 0.025) / 0.38, 0.0, 1.0), 1.35) * 0.72
    alpha = np.clip(np.maximum(core_alpha, glow_alpha), 0.0, 1.0)
    alpha[max_c < 0.028] = 0.0
    rgb = np.clip(crop / np.maximum(alpha[..., None], 1e-4), 0.0, 1.0)
    aura_t = smoothstep(0.02, 0.35, alpha)[..., None]
    pink_aura = np.array([1.0, 0.36, 0.68], dtype=np.float32)[None, None, :]
    rgb = rgb * aura_t + pink_aura * (1.0 - aura_t)
    rgb[alpha <= 0.0] = 0.0
    out_img = Image.fromarray((np.dstack([rgb, alpha]) * 255.0 + 0.5).astype(np.uint8), mode="RGBA")
    if out_img.width > 960:
        out_img = out_img.resize((960, max(1, round(out_img.height * 960 / out_img.width))), Image.Resampling.LANCZOS)
    out_img.save(dst, format="PNG", optimize=True)


def build_cosmos(src: Path, dst: Path) -> None:
    img = Image.open(src).convert("RGB")
    if img.width > 1920:
        img = img.resize((1920, max(1, round(img.height * 1920 / img.width))), Image.Resampling.LANCZOS)
    img.save(dst, format="WEBP", quality=90, method=6)


# =============================================================================
# 3. True Rigid-Body 3D GN-0000 00 Gundam Binary Asset (GN00 v2)
# =============================================================================
def _load_glb_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = path.read_bytes()
    magic, _version, length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise RuntimeError(f"Expected glTF binary (.glb), got {magic!r}")
    offset = 12
    gltf, bin_chunk = None, None
    while offset < length:
        clen, ctype = struct.unpack_from("<I4s", data, offset)
        offset += 8
        cdata = data[offset:offset + clen]
        offset += clen
        if ctype == b"JSON":
            gltf = json.loads(cdata.decode("utf-8"))
        elif ctype == b"BIN\x00":
            bin_chunk = cdata

    def read_acc(idx: int) -> np.ndarray:
        acc = gltf["accessors"][idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        bo = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        count = acc["count"]
        cmap = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
        tdims = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
        dt, d = cmap[acc["componentType"]], tdims[acc["type"]]
        arr = np.frombuffer(bin_chunk, dtype=dt, count=count * d, offset=bo)
        return arr.reshape(count, d).copy() if d > 1 else arr.copy()

    all_v, all_f = [], []
    v_off = 0
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            pos = read_acc(prim["attributes"]["POSITION"]).astype(np.float32)
            if "indices" in prim:
                idx = read_acc(prim["indices"]).astype(np.int32).reshape(-1, 3)
            else:
                idx = np.arange(len(pos), dtype=np.int32).reshape(-1, 3)
            all_v.append(pos)
            all_f.append(idx + v_off)
            v_off += len(pos)
    return np.vstack(all_v), np.vstack(all_f)


def _keep_largest_component(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Strip any degenerate spiderweb triangles first
    e0 = np.linalg.norm(verts[faces[:, 1]] - verts[faces[:, 0]], axis=1)
    e1 = np.linalg.norm(verts[faces[:, 2]] - verts[faces[:, 1]], axis=1)
    e2 = np.linalg.norm(verts[faces[:, 0]] - verts[faces[:, 2]], axis=1)
    faces = faces[(e0 < 0.045) & (e1 < 0.045) & (e2 < 0.045)]

    n = len(verts)
    adj: list[list[int]] = [[] for _ in range(n)]
    for a, b, c in faces:
        adj[a].append(b); adj[a].append(c)
        adj[b].append(a); adj[b].append(c)
        adj[c].append(a); adj[c].append(b)

    visited = np.zeros(n, dtype=np.bool_)
    best_comp: list[int] = []
    for i in range(n):
        if visited[i] or not adj[i]:
            continue
        q = deque([i])
        visited[i] = True
        comp = []
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        if len(comp) > len(best_comp):
            best_comp = comp

    keep_v = np.zeros(n, dtype=np.bool_)
    keep_v[best_comp] = True
    faces = faces[keep_v[faces[:, 0]] & keep_v[faces[:, 1]] & keep_v[faces[:, 2]]]
    used = np.unique(faces)
    remap = np.full(n, -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    return verts[used], remap[faces]


def _qem_decimate(verts: np.ndarray, faces: np.ndarray, cell_size: float = 0.0175) -> tuple[np.ndarray, np.ndarray]:
    """Garland-Heckbert Quadric Error Metric clustering preserving razor-sharp mecha facets."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    area = np.linalg.norm(cross, axis=1)
    valid = area > 1e-10
    v0, cross, area, faces = v0[valid], cross[valid], area[valid], faces[valid]
    nrm = cross / area[:, None]
    d = -np.einsum("ij,ij->i", nrm, v0)
    w = np.sqrt(area)
    p = np.column_stack([nrm, d]) * w[:, None]

    # Slightly finer effective resolution on the Head (y > 0.66) by scaling head coords softly?
    # Better: uniform crisp cell_size=0.0170 across the suit keeps every joint seamlessly watertight!
    bmin = verts.min(axis=0)
    grid = np.floor((verts - bmin) / cell_size).astype(np.int64)
    gmax = grid.max(axis=0) + 1
    keys = (grid[:, 0] * gmax[1] + grid[:, 1]) * gmax[2] + grid[:, 2]
    uniq_keys, inv = np.unique(keys, return_inverse=True)
    num_cells = len(uniq_keys)

    cell_count = np.bincount(inv, minlength=num_cells).astype(np.float64)
    cell_mean = np.zeros((num_cells, 3), dtype=np.float64)
    for ax in range(3):
        cell_mean[:, ax] = np.bincount(inv, weights=verts[:, ax], minlength=num_cells) / np.maximum(cell_count, 1.0)

    f_cells = inv[faces]
    q = np.zeros((num_cells, 9), dtype=np.float64)
    terms = [
        p[:, 0] * p[:, 0], p[:, 0] * p[:, 1], p[:, 0] * p[:, 2],
        p[:, 1] * p[:, 1], p[:, 1] * p[:, 2], p[:, 2] * p[:, 2],
        p[:, 0] * p[:, 3], p[:, 1] * p[:, 3], p[:, 2] * p[:, 3],
    ]
    for corner in range(3):
        cidx = f_cells[:, corner]
        for k, t in enumerate(terms):
            np.add.at(q[:, k], cidx, t)

    reg = 2.5e-3 * np.maximum(q[:, 0] + q[:, 3] + q[:, 5], 1e-6)
    A = np.zeros((num_cells, 3, 3), dtype=np.float64)
    A[:, 0, 0] = q[:, 0] + reg
    A[:, 0, 1] = A[:, 1, 0] = q[:, 1]
    A[:, 0, 2] = A[:, 2, 0] = q[:, 2]
    A[:, 1, 1] = q[:, 3] + reg
    A[:, 1, 2] = A[:, 2, 1] = q[:, 4]
    A[:, 2, 2] = q[:, 5] + reg

    rhs = np.zeros((num_cells, 3), dtype=np.float64)
    rhs[:, 0] = -q[:, 6] + reg * cell_mean[:, 0]
    rhs[:, 1] = -q[:, 7] + reg * cell_mean[:, 1]
    rhs[:, 2] = -q[:, 8] + reg * cell_mean[:, 2]

    try:
        new_verts = np.linalg.solve(A, rhs[..., None])[..., 0]
    except np.linalg.LinAlgError:
        new_verts = cell_mean.copy()

    too_far = np.linalg.norm(new_verts - cell_mean, axis=1) > (cell_size * 0.85)
    new_verts[too_far] = cell_mean[too_far]

    nf = f_cells
    non_deg = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
    nf = nf[non_deg]
    _, uniq_f = np.unique(np.sort(nf, axis=1), axis=0, return_index=True)
    nf = nf[uniq_f]

    # Filter any abnormally stretched decimated triangles
    d0 = np.linalg.norm(new_verts[nf[:, 1]] - new_verts[nf[:, 0]], axis=1)
    d1 = np.linalg.norm(new_verts[nf[:, 2]] - new_verts[nf[:, 1]], axis=1)
    d2 = np.linalg.norm(new_verts[nf[:, 0]] - new_verts[nf[:, 2]], axis=1)
    max_edge = cell_size * 3.2
    nf = nf[(d0 < max_edge) & (d1 < max_edge) & (d2 < max_edge)]

    # Ensure even number of faces so uint16 index section is always 4-byte aligned
    if len(nf) % 2 == 1:
        nf = nf[:-1]

    used = np.unique(nf)
    remap = np.full(num_cells, -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    return new_verts[used].astype(np.float32), remap[nf].astype(np.int32)


def _compute_normals_and_curvature(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    flen = np.linalg.norm(fn, axis=1, keepdims=True)
    fn_unit = fn / np.maximum(flen, 1e-8)

    vn = np.zeros_like(verts, dtype=np.float64)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    vn_unit = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)

    # Geometric sharpness / curvature: angular deviation between each incident face normal and vertex normal
    curv_sum = np.zeros(len(verts), dtype=np.float64)
    curv_cnt = np.zeros(len(verts), dtype=np.float64)
    for k in range(3):
        idx = faces[:, k]
        dots = np.clip(np.einsum("ij,ij->i", fn_unit, vn_unit[idx]), -1.0, 1.0)
        dev = 1.0 - dots
        np.add.at(curv_sum, idx, dev)
        np.add.at(curv_cnt, idx, 1.0)
    curv = np.sqrt(np.clip(curv_sum / np.maximum(curv_cnt, 1.0), 0.0, 1.0))
    curv = np.clip(curv * 2.1, 0.0, 1.0)
    return vn_unit.astype(np.float32), curv.astype(np.float32)


def _classify_3d_zones(pts: np.ndarray) -> np.ndarray:
    """Assign clean anatomical GN-0000 3D zones without blocky vertex patches:
       1 = Standard armor shell
       2 = High-detail Head/V-fins & Clenched Fists
       3 = Chest GN Condenser core (smoothly shaded in fragment shader; particle density boost)
       4 = Twin GN Drive cones (shoulder particle emitters)
    """
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    zone = np.ones(len(pts), dtype=np.uint8)

    # Head / Face / Dual V-fins + Clenched Fists -> Zone 2
    is_head = (np.abs(x) < 0.19) & (y > 0.67)
    is_fists = (np.abs(x) > 0.30) & (np.abs(x) < 0.50) & (y > 0.03) & (y < 0.24)
    zone[is_head | is_fists] = 2

    # Twin GN Drive shoulder cones -> Zone 4
    is_drives = (np.abs(x) > 0.52) & (y > 0.54) & (y < 0.92)
    zone[is_drives] = 4

    # Compact circular Chest GN Condenser core -> Zone 3 (pixel-exact eyes/sensors shaded in FS)
    is_chest_core = (x * x + (y - 0.555) ** 2 < 0.044 ** 2) & (z > 0.205)
    zone[is_chest_core] = 3
    return zone


def _extract_crease_segments(
    verts: np.ndarray, faces: np.ndarray, zones: np.ndarray, angle_deg: float = 21.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract clean 3D sharp mechanical crease edges from the decimated rigid mesh."""
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-8)

    e01 = np.sort(faces[:, [0, 1]], axis=1)
    e12 = np.sort(faces[:, [1, 2]], axis=1)
    e20 = np.sort(faces[:, [2, 0]], axis=1)
    all_e = np.vstack([e01, e12, e20])
    f_idx = np.concatenate([np.arange(len(faces)), np.arange(len(faces)), np.arange(len(faces))])

    n_v = len(verts)
    key = all_e[:, 0].astype(np.int64) * n_v + all_e[:, 1].astype(np.int64)
    order = np.argsort(key)
    key_s, e_s, f_s = key[order], all_e[order], f_idx[order]

    same = key_s[:-1] == key_s[1:]
    pair_idx = np.nonzero(same)[0]
    dots = np.einsum("ij,ij->i", fn[f_s[pair_idx]], fn[f_s[pair_idx + 1]])

    # Use slightly lower threshold on Head & Fists for extra-crisp mechanical linework
    e_pairs = e_s[pair_idx]
    e_zone = np.maximum(zones[e_pairs[:, 0]], zones[e_pairs[:, 1]])
    thresh = np.where(e_zone >= 2, np.cos(np.radians(angle_deg - 4.0)), np.cos(np.radians(angle_deg)))
    edge_len = np.linalg.norm(verts[e_pairs[:, 1]] - verts[e_pairs[:, 0]], axis=1)
    mask = (dots < thresh) & (edge_len > 0.004) & (edge_len < 0.055)

    creases = e_pairs[mask]
    sharp = np.clip((1.0 - dots[mask]) * 1.35, 0.25, 1.0).astype(np.float32)
    czone = e_zone[mask]

    p0 = verts[creases[:, 0]]
    p1 = verts[creases[:, 1]]
    pts = np.empty((len(creases) * 2, 3), dtype=np.float32)
    pts[0::2] = p0
    pts[1::2] = p1
    z_out = np.repeat(czone, 2)
    w_out = np.repeat(sharp, 2)
    return pts, z_out, w_out


def _build_cad_accent_lines(hi_verts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build razor-sharp 3D holographic CAD reticles welded directly onto the GN-0000 3D landmarks:
       - Glowing Twin Gundam Eyes & Forehead Sensor Diamond
       - Concentric 3D Chest GN Condenser Rings
       - 3D Twin GN Drive Cone Rings & Meridian Lines
       - 3D Knee / Forearm Condenser Reticle Rings
    """
    seg_p: list[np.ndarray] = []
    seg_z: list[int] = []
    seg_w: list[float] = []

    def add_seg(a: np.ndarray, b: np.ndarray, zone: int, weight: float) -> None:
        seg_p.append(np.asarray(a, dtype=np.float32))
        seg_p.append(np.asarray(b, dtype=np.float32))
        seg_z.extend([zone, zone])
        seg_w.extend([weight, weight])

    def add_loop(pts: list[np.ndarray], zone: int, weight: float, closed: bool = True) -> None:
        n = len(pts)
        for i in range(n if closed else n - 1):
            add_seg(pts[i], pts[(i + 1) % n], zone, weight)

    def sample_front_z(x0: float, y0: float, r: float = 0.022, fallback: float = 0.15) -> float:
        m = ((hi_verts[:, 0] - x0) ** 2 + (hi_verts[:, 1] - y0) ** 2 < r * r) & (hi_verts[:, 2] > 0)
        return float(hi_verts[m, 2].max()) if m.any() else fallback

    # 1. Twin Glowing 3D Gundam Eyes (sleek sharp mecha optics sitting cleanly inside the visor)
    for s in (-1.0, 1.0):
        raw_eye = [
            (s * 0.016, 0.792),
            (s * 0.050, 0.803),
            (s * 0.047, 0.794),
            (s * 0.018, 0.786),
        ]
        eye_pts = [np.array([ex, ey, sample_front_z(ex, ey, 0.016, 0.148) + 0.007], dtype=np.float32) for ex, ey in raw_eye]
        add_loop(eye_pts, zone=3, weight=1.0, closed=True)
        add_seg(
            (eye_pts[0] + eye_pts[3]) * 0.5,
            (eye_pts[1] + eye_pts[2]) * 0.5,
            zone=3,
            weight=1.0,
        )

    # 2. Forehead Main Camera Crystal Diamond (compact vertical mecha sensor)
    fh_z = sample_front_z(0.0, 0.856, 0.018, 0.149) + 0.008
    fh_pts = [
        np.array([0.0, 0.870, fh_z - 0.002], dtype=np.float32),
        np.array([0.010, 0.855, fh_z], dtype=np.float32),
        np.array([0.0, 0.840, fh_z + 0.002], dtype=np.float32),
        np.array([-0.010, 0.855, fh_z], dtype=np.float32),
    ]
    add_loop(fh_pts, zone=3, weight=0.95, closed=True)

    # 3. Chest GN Condenser Concentric 3D Rings (welded onto the chest prow at y=0.555)
    cz_base = sample_front_z(0.0, 0.555, 0.032, 0.253) + 0.005
    for rad, n_pts, z_lift, w_val in [
        (0.018, 20, 0.006, 1.00),
        (0.034, 28, 0.003, 0.92),
        (0.049, 32, -0.002, 0.78),
    ]:
        ring = []
        for i in range(n_pts):
            ang = 2.0 * np.pi * i / n_pts
            rx = np.cos(ang) * rad
            ry = 0.555 + np.sin(ang) * rad
            rz = cz_base + z_lift - abs(rx) * 0.24 - abs(ry - 0.555) * 0.12
            ring.append(np.array([rx, ry, rz], dtype=np.float32))
        add_loop(ring, zone=3, weight=w_val, closed=True)
    for k in range(4):
        ang = k * (np.pi * 0.5) + np.pi * 0.25
        p_in = np.array([np.cos(ang) * 0.020, 0.555 + np.sin(ang) * 0.020, cz_base + 0.003], dtype=np.float32)
        p_out = np.array([np.cos(ang) * 0.055, 0.555 + np.sin(ang) * 0.055, cz_base - 0.006], dtype=np.float32)
        add_seg(p_in, p_out, zone=3, weight=0.84)

    # 4. Twin GN Drive Cones: 3D Coaxial Rings & Meridians aligned to actual mesh Drive axes!
    for s in (-1.0, 1.0):
        base_c = np.array([s * 0.575, 0.728, -0.045], dtype=np.float32)
        tip = np.array([s * 0.772, 0.795, -0.027], dtype=np.float32)
        axis = tip - base_c
        axis_len = float(np.linalg.norm(axis))
        u_ax = axis / axis_len
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        v_ax = np.cross(u_ax, ref)
        v_ax /= float(np.linalg.norm(v_ax))
        w_ax = np.cross(u_ax, v_ax)

        # 5 concentric holographic rings tapering along the real GN Drive cone
        ring_specs = [
            (0.06, 0.114, 0.78),
            (0.28, 0.095, 0.88),
            (0.52, 0.070, 0.94),
            (0.76, 0.042, 0.98),
            (0.95, 0.015, 1.00),
        ]
        rings = []
        n_seg = 24
        for t, r_cone, w_val in ring_specs:
            c = base_c + axis * t
            pts = [
                c + (np.cos(2 * np.pi * i / n_seg) * v_ax + np.sin(2 * np.pi * i / n_seg) * w_ax) * r_cone
                for i in range(n_seg)
            ]
            add_loop(pts, zone=4, weight=w_val, closed=True)
            rings.append(pts)
        # 8 crisp meridian struts from base ring to cone tip
        for i in range(0, n_seg, 3):
            add_seg(rings[0][i], tip, zone=4, weight=0.85)

    return np.vstack(seg_p), np.array(seg_z, dtype=np.uint8), np.array(seg_w, dtype=np.float32)


def _sample_hires_3d_particles(
    hi_verts: np.ndarray, hi_faces: np.ndarray, target_points: int = 48000
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample crisp rigid 3D surface particles directly on the 1,088,938-face high-resolution GN-0000 mesh."""
    v0 = hi_verts[hi_faces[:, 0]]
    v1 = hi_verts[hi_faces[:, 1]]
    v2 = hi_verts[hi_faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    area = np.linalg.norm(cross, axis=1)
    nrm = cross / np.maximum(area[:, None], 1e-8)
    centers = (v0 + v1 + v2) / 3.0

    zones = _classify_3d_zones(centers)
    # Importance-weight sampling: ultra-dense crisp face/V-fins, clenched fists, glowing condensers & Twin GN Drives!
    w = area.astype(np.float64)
    w *= np.where(zones == 2, 2.5, 1.0)
    w *= np.where(zones == 3, 3.8, 1.0)
    w *= np.where(zones == 4, 2.2, 1.0)
    # Slightly favor front-facing (+Z) armor so the viewer sees super-crisp detail while full 360° back stays populated
    w *= np.where(nrm[:, 2] >= -0.15, 1.35, 0.78)
    w /= w.sum()

    rng = np.random.default_rng(20070000)
    f_choice = rng.choice(len(hi_faces), size=target_points, replace=True, p=w)

    # Uniform barycentric sampling inside each chosen triangle (100% locked onto true 3D surface!)
    r1 = np.sqrt(rng.uniform(0.0, 1.0, size=target_points)).astype(np.float32)
    r2 = rng.uniform(0.0, 1.0, size=target_points).astype(np.float32)
    a = (1.0 - r1)[:, None]
    b = (r1 * (1.0 - r2))[:, None]
    c = (r1 * r2)[:, None]

    pts = a * v0[f_choice] + b * v1[f_choice] + c * v2[f_choice]
    p_nrm = nrm[f_choice].astype(np.float32)
    p_zone = zones[f_choice]

    # Weight favors front/grazing contours & hot cores
    p_weight = np.clip(0.45 + 0.35 * np.abs(p_nrm[:, 2]) + 0.25 * (p_zone >= 2), 0.28, 1.0).astype(np.float32)
    p_weight[p_zone == 3] = 1.0
    p_seed = rng.uniform(0.0, 1.0, size=target_points).astype(np.float32)
    return pts.astype(np.float32), p_nrm, p_zone, p_weight, p_seed


def build_gundam_3d_bin(mesh_src: Path, bin_dst: Path) -> None:
    """Compile cleaned 3D GLB mesh into compact GN00 v2 binary (mesh + 3D creases + 48,000 hi-res 3D points)."""
    hi_verts, hi_faces = _load_glb_mesh(mesh_src)
    hi_verts, hi_faces = _keep_largest_component(hi_verts, hi_faces)

    # Normalize to exact centered Y-up [-1, +1] height coordinates
    bmin, bmax = hi_verts.min(axis=0), hi_verts.max(axis=0)
    hi_verts = (hi_verts - (bmin + bmax) * 0.5) * (2.0 / (bmax[1] - bmin[1]))

    # 1. QEM-decimate into watertight, sharp-faceted rigid 3D mesh (~25k verts, ~50k tris)
    mv, mf = _qem_decimate(hi_verts, hi_faces, cell_size=0.0172)
    mn, mcurv = _compute_normals_and_curvature(mv, mf)
    mzone = _classify_3d_zones(mv)
    if len(mv) >= 65535:
        raise RuntimeError(f"Decimated vertex count {len(mv)} exceeds uint16 limit")

    # 2. Extract sharp 3D crease lines + welded 3D CAD accent reticles
    crease_pts, crease_z, crease_w = _extract_crease_segments(mv, mf, mzone, angle_deg=21.5)
    cad_pts, cad_z, cad_w = _build_cad_accent_lines(hi_verts)
    line_pts = np.vstack([crease_pts, cad_pts])
    line_z = np.concatenate([crease_z, cad_z])
    line_w = np.concatenate([crease_w, cad_w])

    # 3. Sample 48,000 hi-res 3D rigid surface particles directly from the 1,088,938-face master mesh
    pt_pos, pt_nrm, pt_zone, pt_w, pt_seed = _sample_hires_3d_particles(hi_verts, hi_faces, target_points=48000)

    # Compute tight global quantization scales
    sx = float(max(np.abs(mv[:, 0]).max(), np.abs(line_pts[:, 0]).max(), np.abs(pt_pos[:, 0]).max(), 0.5)) * 1.02
    sy = float(max(np.abs(mv[:, 1]).max(), np.abs(line_pts[:, 1]).max(), np.abs(pt_pos[:, 1]).max(), 0.8)) * 1.02
    sz = float(max(np.abs(mv[:, 2]).max(), np.abs(line_pts[:, 2]).max(), np.abs(pt_pos[:, 2]).max(), 0.25)) * 1.02

    mesh_verts_n = len(mv)
    mesh_indices_n = len(mf) * 3
    line_verts_n = len(line_pts)
    point_n = len(pt_pos)

    header = struct.pack(
        "<4sIIIIIfffI",
        b"GN00", 2,
        mesh_verts_n, mesh_indices_n, line_verts_n, point_n,
        sx, sy, sz, 0,
    )

    mv_dtype = np.dtype([
        ("x", "<i2"), ("y", "<i2"), ("z", "<i2"),
        ("nx", "i1"), ("ny", "i1"), ("nz", "i1"),
        ("zone", "u1"), ("curv", "u1"), ("pad", "u1"),
    ])
    mv_arr = np.empty(mesh_verts_n, dtype=mv_dtype)
    mv_arr["x"] = np.clip(np.round(mv[:, 0] / sx * 32767.0), -32767, 32767).astype("<i2")
    mv_arr["y"] = np.clip(np.round(mv[:, 1] / sy * 32767.0), -32767, 32767).astype("<i2")
    mv_arr["z"] = np.clip(np.round(mv[:, 2] / sz * 32767.0), -32767, 32767).astype("<i2")
    mv_arr["nx"] = np.clip(np.round(mn[:, 0] * 127.0), -127, 127).astype("i1")
    mv_arr["ny"] = np.clip(np.round(mn[:, 1] * 127.0), -127, 127).astype("i1")
    mv_arr["nz"] = np.clip(np.round(mn[:, 2] * 127.0), -127, 127).astype("i1")
    mv_arr["zone"] = mzone
    mv_arr["curv"] = np.clip(np.round(mcurv * 255.0), 0, 255).astype("u1")
    mv_arr["pad"] = 0

    mi_arr = mf.astype("<u2").ravel()

    line_dtype = np.dtype([
        ("x", "<i2"), ("y", "<i2"), ("z", "<i2"),
        ("zone", "u1"), ("weight", "u1"),
    ])
    line_arr = np.empty(line_verts_n, dtype=line_dtype)
    line_arr["x"] = np.clip(np.round(line_pts[:, 0] / sx * 32767.0), -32767, 32767).astype("<i2")
    line_arr["y"] = np.clip(np.round(line_pts[:, 1] / sy * 32767.0), -32767, 32767).astype("<i2")
    line_arr["z"] = np.clip(np.round(line_pts[:, 2] / sz * 32767.0), -32767, 32767).astype("<i2")
    line_arr["zone"] = line_z
    line_arr["weight"] = np.clip(np.round(line_w * 255.0), 0, 255).astype("u1")

    pt_dtype = np.dtype([
        ("x", "<i2"), ("y", "<i2"), ("z", "<i2"),
        ("nx", "i1"), ("ny", "i1"), ("nz", "i1"),
        ("zone", "u1"), ("weight", "u1"), ("seed", "u1"),
    ])
    pt_arr = np.empty(point_n, dtype=pt_dtype)
    pt_arr["x"] = np.clip(np.round(pt_pos[:, 0] / sx * 32767.0), -32767, 32767).astype("<i2")
    pt_arr["y"] = np.clip(np.round(pt_pos[:, 1] / sy * 32767.0), -32767, 32767).astype("<i2")
    pt_arr["z"] = np.clip(np.round(pt_pos[:, 2] / sz * 32767.0), -32767, 32767).astype("<i2")
    pt_arr["nx"] = np.clip(np.round(pt_nrm[:, 0] * 127.0), -127, 127).astype("i1")
    pt_arr["ny"] = np.clip(np.round(pt_nrm[:, 1] * 127.0), -127, 127).astype("i1")
    pt_arr["nz"] = np.clip(np.round(pt_nrm[:, 2] * 127.0), -127, 127).astype("i1")
    pt_arr["zone"] = pt_zone
    pt_arr["weight"] = np.clip(np.round(pt_w * 255.0), 0, 255).astype("u1")
    pt_arr["seed"] = np.clip(np.round(pt_seed * 255.0), 0, 255).astype("u1")

    payload = header + mv_arr.tobytes() + mi_arr.tobytes() + line_arr.tobytes() + pt_arr.tobytes()
    bin_dst.write_bytes(payload)
    print(
        f"[holo3d] {bin_dst.relative_to(ROOT)} "
        f"(v2: {mesh_verts_n:,} mesh verts, {mesh_indices_n // 3:,} tris, "
        f"{line_verts_n // 2:,} 3D crease/CAD lines, {point_n:,} 3D pts, {len(payload):,} B)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build offline Trans-AM crest, favicons & true 3D GN-0000 binary.")
    parser.add_argument("--crest", type=Path, default=DEFAULT_SOURCES["crest"])
    parser.add_argument("--mesh", type=Path, default=DEFAULT_SOURCES["mesh"])
    parser.add_argument("--logo", type=Path, default=DEFAULT_SOURCES["logo"])
    parser.add_argument("--cosmos", type=Path, default=DEFAULT_SOURCES["cosmos"])
    parser.add_argument("--all", action="store_true", help="Also rebuild logo and Milky Way cosmos assets.")
    args = parser.parse_args()

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    if args.all or not (ASSETS_DIR / "transam-logo.png").is_file():
        build_logo(args.logo, ASSETS_DIR / "transam-logo.png")
    if args.all or not (ASSETS_DIR / "cosmos-milkyway.webp").is_file():
        build_cosmos(args.cosmos, ASSETS_DIR / "cosmos-milkyway.webp")
    build_crest_and_favicons(args.crest)
    build_gundam_3d_bin(args.mesh, ASSETS_DIR / "gn0000-holo.bin")


if __name__ == "__main__":
    main()
