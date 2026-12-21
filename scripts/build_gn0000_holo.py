#!/usr/bin/env python3
"""
High-precision parametric 3D hologram builder for GN-0000 00 Gundam.

Sculpted directly against official GN-0000 00 Gundam reference art (Kanetake Ebikawa):
  - Iconic Head Unit:
      * Steeply vertical narrow inner V-fin (gold twin prongs rising high!)
      * Sleek wide lower outer V-fin sweeping outward (~25 deg)
      * Prominent angular pentagonal forehead sensor jewel & tall mohawk crest
      * Swept-back pointed temple/ear fins + circular ear GN Condensers
      * Aggressive overhanging brow, fierce dual eyes, downward cheek blades
  - Iconic Twin GN Drive Shoulder Binders:
      * Broad, swept angular shoulder-binder shields framing the upper torso
      * Crisp conical Twin GN Drives protruding outward-upward from the outer
        binder faces with recessed thruster vents, stepped cone rings, and
        conical particle emission streams
      * Articulated rear backpack sub-arm booms connecting the twin binders
  - Heroic Sculpted Torso & Minimal 00 Waist:
      * Forward-thrust angular shield-prow sternum with integrated circular GN
        Condenser core, recessed diagonal chest vents, and sharp clavicle fins
      * Narrow athletic segmented abdomen tapering into 00's signature sleek
        V-chevron front waist belt (exposing athletic hip/thigh geometry!)
      * Angled side skirt blocks + rear twin GN Beam Saber hilts
  - Sleek Arms & Athletic Legs:
      * Tight angular shoulder pauldrons tucked under the Twin Drive binders
      * Sculpted forearms with circular elbow & wrist GN Condensers
      * Long athletic legs with contoured thighs, 00-signature rounded-faceted
        knee armor, circular outer knee/calf GN Condensers, slim tapered ankles,
        and sharp wedge high-heel feet

Outputs compact binary asset (`dist/assets/gn0000-holo.bin`) for pure WebGL.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import struct
import numpy as np

# Zone identifiers shared with WebGL shaders
ZONE_FRAME = 0      # Inner mechanical frame & structural joints
ZONE_ARMOR = 1      # Primary armored silhouette
ZONE_FEATURE = 2    # High-contrast hero contours (Double V-fin, crest, chest prow, binder edges)
ZONE_CONDENSER = 3  # Glowing GN Condensers & optical sensors (eyes, chest core, elbows, wrists, knees)
ZONE_GN_DRIVE = 4   # Twin GN Drive cones, vents, emission rings, particle flow emitters

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "dist" / "assets" / "gn0000-holo.bin"


def normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def make_transform(pos=(0.0, 0.0, 0.0), rx=0.0, ry=0.0, rz=0.0) -> tuple[np.ndarray, np.ndarray]:
    R = rot_y(ry) @ rot_x(rx) @ rot_z(rz)
    t = np.array(pos, dtype=np.float64)
    return R, t


def apply_tf(pts: np.ndarray, tf: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
    if tf is None:
        return pts
    R, t = tf
    return pts @ R.T + t


def apply_rot(vecs: np.ndarray, tf: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
    if tf is None:
        return vecs
    R, _ = tf
    return vecs @ R.T


def octagon_profile(rx: float, rz: float, bevel: float = 0.34, z_shift: float = 0.0) -> np.ndarray:
    bx = rx * (1.0 - bevel)
    bz = rz * (1.0 - bevel)
    pts = np.array([
        [rx, 0.0, bz],
        [bx, 0.0, rz],
        [-bx, 0.0, rz],
        [-rx, 0.0, bz],
        [-rx, 0.0, -bz],
        [-bx, 0.0, -rz],
        [bx, 0.0, -rz],
        [rx, 0.0, -bz],
    ], dtype=np.float64)
    pts[:, 2] += z_shift
    return pts


def circle_profile(radius: float, segments: int = 20, axis: str = "y") -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    c = np.cos(angles) * radius
    s = np.sin(angles) * radius
    z = np.zeros_like(angles)
    if axis == "y":
        return np.stack([c, z, s], axis=-1)
    if axis == "z":
        return np.stack([c, s, z], axis=-1)
    return np.stack([z, c, s], axis=-1)


class HoloBuilder:
    def __init__(self, seed: int = 2308):
        self.rng = np.random.default_rng(seed)
        self.line_p0: list[np.ndarray] = []
        self.line_p1: list[np.ndarray] = []
        self.line_zone: list[int] = []
        self.line_weight: list[float] = []

        self.pts: list[np.ndarray] = []
        self.norms: list[np.ndarray] = []
        self.pt_zone: list[np.ndarray] = []
        self.pt_weight: list[np.ndarray] = []

    def add_line(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        zone: int = ZONE_ARMOR,
        weight: float = 0.72,
        mirror: bool = False,
        edge_pts_per_m: float = 0.0,
        normal_hint: np.ndarray | None = None,
    ):
        p0 = np.asarray(p0, dtype=np.float64)
        p1 = np.asarray(p1, dtype=np.float64)
        length = float(np.linalg.norm(p1 - p0))
        if length < 1e-4:
            return
        self.line_p0.append(p0)
        self.line_p1.append(p1)
        self.line_zone.append(zone)
        self.line_weight.append(weight)

        if edge_pts_per_m > 0.0:
            n_pts = max(1, int(round(length * edge_pts_per_m)))
            ts = (np.arange(n_pts) + self.rng.uniform(0.15, 0.85, size=n_pts)) / n_pts
            ep = p0[None, :] * (1.0 - ts[:, None]) + p1[None, :] * ts[:, None]
            if normal_hint is None:
                nrm = normalize(ep - np.array([0.0, ep[0, 1], 0.0]))
            else:
                nrm = np.broadcast_to(normalize(np.asarray(normal_hint, dtype=np.float64)), ep.shape).copy()
            self._append_points(ep, nrm, zone, min(1.0, weight + 0.12))

        if mirror:
            m0, m1 = p0.copy(), p1.copy()
            m0[0], m1[0] = -m0[0], -m1[0]
            mh = None
            if normal_hint is not None:
                mh = np.asarray(normal_hint, dtype=np.float64).copy()
                mh[0] = -mh[0]
            self.add_line(m0, m1, zone=zone, weight=weight, mirror=False, edge_pts_per_m=edge_pts_per_m, normal_hint=mh)

    def add_polyline(
        self,
        pts: np.ndarray,
        closed: bool = False,
        zone: int = ZONE_ARMOR,
        weight: float = 0.72,
        mirror: bool = False,
        edge_pts_per_m: float = 0.0,
    ):
        pts = np.asarray(pts, dtype=np.float64)
        count = len(pts) if closed else len(pts) - 1
        for i in range(count):
            self.add_line(
                pts[i], pts[(i + 1) % len(pts)],
                zone=zone, weight=weight, mirror=mirror, edge_pts_per_m=edge_pts_per_m,
            )

    def _append_points(self, pts: np.ndarray, norms: np.ndarray, zone: int, weight: float):
        if len(pts) == 0:
            return
        self.pts.append(pts.astype(np.float64))
        self.norms.append(norms.astype(np.float64))
        self.pt_zone.append(np.full(len(pts), zone, dtype=np.uint8))
        w = np.clip(weight + self.rng.normal(0.0, 0.05, size=len(pts)), 0.14, 1.0)
        self.pt_weight.append(w.astype(np.float64))

    def add_quad_surface(
        self,
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        d: np.ndarray,
        zone: int = ZONE_ARMOR,
        density: float = 70.0,
        weight: float = 0.70,
        mirror: bool = False,
        flip_normal: bool = False,
    ):
        e1 = b - a
        e2 = c - a
        e3 = d - a
        n1 = np.cross(e1, e2)
        n2 = np.cross(e2, e3)
        area1 = 0.5 * float(np.linalg.norm(n1))
        area2 = 0.5 * float(np.linalg.norm(n2))
        total_area = area1 + area2
        if total_area < 1e-6:
            return
        nrm = normalize(n1 + n2)
        if flip_normal:
            nrm = -nrm

        count = int(self.rng.poisson(total_area * density))
        if count == 0 and total_area * density > 0.35:
            count = 1
        if count > 0:
            u = self.rng.random(count)
            v = self.rng.random(count)
            choose_t2 = self.rng.random(count) > (area1 / total_area)
            fold = (u + v) > 1.0
            u = np.where(fold, 1.0 - u, u)
            v = np.where(fold, 1.0 - v, v)
            p_t1 = a[None, :] + u[:, None] * e1[None, :] + v[:, None] * e2[None, :]
            p_t2 = a[None, :] + u[:, None] * e2[None, :] + v[:, None] * e3[None, :]
            pts = np.where(choose_t2[:, None], p_t2, p_t1)
            norms = np.broadcast_to(nrm, pts.shape).copy()
            self._append_points(pts, norms, zone, weight)

        if mirror:
            ma, mb, mc, md = a.copy(), b.copy(), c.copy(), d.copy()
            ma[0], mb[0], mc[0], md[0] = -ma[0], -mb[0], -mc[0], -md[0]
            self.add_quad_surface(ma, md, mc, mb, zone=zone, density=density, weight=weight, mirror=False, flip_normal=flip_normal)

    def add_loft(
        self,
        sections: list[np.ndarray],
        tf: tuple[np.ndarray, np.ndarray] | None = None,
        closed_ring: bool = True,
        cap_start: bool = True,
        cap_end: bool = True,
        zone: int = ZONE_ARMOR,
        line_zone: int | None = None,
        density: float = 65.0,
        weight: float = 0.72,
        line_weight: float = 0.75,
        rib_step: int = 1,
        ring_indices: list[int] | None = None,
        mirror: bool = False,
        edge_pts_per_m: float = 3.5,
        flip_normal: bool = False,
    ):
        lzone = zone if line_zone is None else line_zone
        rings = [apply_tf(np.asarray(sec, dtype=np.float64), tf) for sec in sections]
        n_rings = len(rings)
        m = len(rings[0])

        center = np.mean(np.concatenate(rings, axis=0), axis=0)
        auto_flip = flip_normal
        if n_rings >= 2 and m >= 3:
            test_n = np.cross(rings[0][1] - rings[0][0], rings[1][1] - rings[0][0])
            mid = 0.25 * (rings[0][0] + rings[0][1] + rings[1][0] + rings[1][1])
            if np.dot(test_n, mid - center) < 0:
                auto_flip = not flip_normal

        edge_count = m if closed_ring else m - 1
        for i in range(n_rings - 1):
            r0, r1 = rings[i], rings[i + 1]
            for j in range(edge_count):
                jn = (j + 1) % m
                self.add_quad_surface(
                    r0[j], r0[jn], r1[jn], r1[j],
                    zone=zone, density=density, weight=weight, mirror=mirror, flip_normal=auto_flip,
                )

        def add_cap(ring: np.ndarray):
            c = np.mean(ring, axis=0)
            for j in range(m):
                jn = (j + 1) % m
                e1, e2 = ring[j] - c, ring[jn] - c
                n = np.cross(e1, e2)
                area = 0.5 * float(np.linalg.norm(n))
                if area < 1e-6:
                    continue
                nrm = normalize(n)
                if np.dot(nrm, c - center) < 0:
                    nrm = -nrm
                cnt = int(self.rng.poisson(area * density * 0.85))
                if cnt > 0:
                    u = self.rng.random(cnt)
                    v = self.rng.random(cnt)
                    fold = (u + v) > 1.0
                    u = np.where(fold, 1.0 - u, u)
                    v = np.where(fold, 1.0 - v, v)
                    pts = c[None, :] + u[:, None] * e1[None, :] + v[:, None] * e2[None, :]
                    norms = np.broadcast_to(nrm, pts.shape).copy()
                    self._append_points(pts, norms, zone, weight * 0.92)
                    if mirror:
                        mp, mn = pts.copy(), norms.copy()
                        mp[:, 0], mn[:, 0] = -mp[:, 0], -mn[:, 0]
                        self._append_points(mp, mn, zone, weight * 0.92)

        if cap_start and closed_ring and m >= 3:
            add_cap(rings[0])
        if cap_end and closed_ring and m >= 3:
            add_cap(rings[-1])

        chosen_rings = ring_indices if ring_indices is not None else list(range(n_rings))
        for idx in chosen_rings:
            is_end = idx in (0, n_rings - 1)
            w = line_weight if is_end else line_weight * 0.80
            epm = edge_pts_per_m if is_end else edge_pts_per_m * 0.55
            self.add_polyline(rings[idx], closed=closed_ring, zone=lzone, weight=w, mirror=mirror, edge_pts_per_m=epm)

        for j in range(0, m, max(1, rib_step)):
            for i in range(n_rings - 1):
                self.add_line(
                    rings[i][j], rings[i + 1][j],
                    zone=lzone, weight=line_weight * 0.86, mirror=mirror,
                    edge_pts_per_m=edge_pts_per_m * 0.65,
                )

    def add_beveled_plate(
        self,
        poly_xy: np.ndarray,
        depth: float,
        bevel: float = 0.14,
        tf: tuple[np.ndarray, np.ndarray] | None = None,
        zone: int = ZONE_ARMOR,
        line_zone: int | None = None,
        density: float = 80.0,
        weight: float = 0.78,
        line_weight: float = 0.84,
        mirror: bool = False,
        edge_pts_per_m: float = 5.0,
    ):
        poly = np.asarray(poly_xy, dtype=np.float64)
        c = np.mean(poly, axis=0)
        inner = c + (poly - c) * max(0.35, 1.0 - bevel)
        hz = depth * 0.5
        hz_mid = hz * 0.62
        s0 = np.column_stack([inner[:, 0], inner[:, 1], np.full(len(poly), -hz)])
        s1 = np.column_stack([poly[:, 0], poly[:, 1], np.full(len(poly), -hz_mid)])
        s2 = np.column_stack([poly[:, 0], poly[:, 1], np.full(len(poly), hz_mid)])
        s3 = np.column_stack([inner[:, 0], inner[:, 1], np.full(len(poly), hz)])
        self.add_loft(
            [s0, s1, s2, s3], tf=tf, closed_ring=True, cap_start=True, cap_end=True,
            zone=zone, line_zone=line_zone, density=density, weight=weight, line_weight=line_weight,
            rib_step=1, ring_indices=[0, 2, 3], mirror=mirror, edge_pts_per_m=edge_pts_per_m,
        )

    def add_revolve(
        self,
        profile_rz: list[tuple[float, float]],
        tf: tuple[np.ndarray, np.ndarray] | None = None,
        segments: int = 24,
        rib_step: int = 4,
        ring_indices: list[int] | None = None,
        zone: int = ZONE_GN_DRIVE,
        line_zone: int | None = None,
        density: float = 95.0,
        weight: float = 0.90,
        line_weight: float = 0.92,
        mirror: bool = False,
        edge_pts_per_m: float = 5.5,
        cap_start: bool = False,
        cap_end: bool = False,
    ):
        angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
        ca, sa = np.cos(angles), np.sin(angles)
        sections = [
            np.stack([ca * max(r, 0.008), sa * max(r, 0.008), np.full_like(ca, z)], axis=-1)
            for r, z in profile_rz
        ]
        self.add_loft(
            sections, tf=tf, closed_ring=True, cap_start=cap_start, cap_end=cap_end,
            zone=zone, line_zone=line_zone, density=density, weight=weight, line_weight=line_weight,
            rib_step=rib_step, ring_indices=ring_indices, mirror=mirror, edge_pts_per_m=edge_pts_per_m,
        )

    def add_condenser_disk(
        self,
        radius: float,
        thickness: float,
        tf: tuple[np.ndarray, np.ndarray],
        mirror: bool = False,
        density: float = 175.0,
    ):
        profile = [
            (radius * 0.84, -thickness * 0.42),
            (radius, -thickness * 0.20),
            (radius, thickness * 0.22),
            (radius * 0.86, thickness * 0.44),
            (radius * 0.55, thickness * 0.62),
            (radius * 0.14, thickness * 0.72),
        ]
        self.add_revolve(
            profile, tf=tf, segments=20, rib_step=5, ring_indices=[1, 3, 4],
            zone=ZONE_CONDENSER, line_zone=ZONE_CONDENSER,
            density=density, weight=0.96, line_weight=0.96, mirror=mirror,
            edge_pts_per_m=8.0, cap_start=False, cap_end=True,
        )


def build_gn0000() -> HoloBuilder:
    b = HoloBuilder(seed=2308)

    # =========================================================================
    # 1. HEAD UNIT (Y = 15.72 .. 19.65) — Exact GN-0000 Reference Match!
    #    Matches uploaded_media_0 & uploaded_media_1:
    #    - Steep, tall, razor-narrow vertical INNER V-fin (gold prongs!)
    #    - Sleek wider lower OUTER V-fin (white blades!)
    #    - Swept-back pointed helmet ear-fins + circular ear GN Condensers
    #    - Prominent red forehead crown sensor jewel & tall armored crest
    # =========================================================================
    # Compact muscular neck tucked deep inside high armored collar
    b.add_loft(
        [
            circle_profile(0.46, 12, "y") + [0.0, 15.10, -0.08],
            circle_profile(0.40, 12, "y") + [0.0, 15.52, -0.02],
            circle_profile(0.42, 12, "y") + [0.0, 15.88, 0.04],
        ],
        zone=ZONE_FRAME, density=65.0, weight=0.56, line_weight=0.60, rib_step=3,
    )
    for sx in (-1.0, 1.0):
        b.add_line([sx * 0.26, 15.20, 0.34], [sx * 0.22, 15.84, 0.38], zone=ZONE_FRAME, weight=0.62, edge_pts_per_m=6.0)

    # Helmet dome — sleek, predatory low-slung brow overhanging fierce eyes
    helmet_sections = [
        np.array([
            [0.74, 16.22, 0.56],
            [0.88, 16.28, 0.04],
            [0.80, 16.18, -0.68],
            [0.40, 16.14, -1.14],
            [-0.40, 16.14, -1.14],
            [-0.80, 16.18, -0.68],
            [-0.88, 16.28, 0.04],
            [-0.74, 16.22, 0.56],
        ]),
        # Sharp low brow ridge
        np.array([
            [0.70, 16.96, 1.08],
            [0.94, 16.96, 0.28],
            [0.88, 16.92, -0.64],
            [0.46, 16.86, -1.28],
            [-0.46, 16.86, -1.28],
            [-0.88, 16.92, -0.64],
            [-0.94, 16.96, 0.28],
            [-0.70, 16.96, 1.08],
        ]),
        np.array([
            [0.52, 17.60, 0.86],
            [0.76, 17.64, 0.14],
            [0.70, 17.58, -0.60],
            [0.36, 17.50, -1.14],
            [-0.36, 17.50, -1.14],
            [-0.70, 17.58, -0.60],
            [-0.76, 17.64, 0.14],
            [-0.52, 17.60, 0.86],
        ]),
        np.array([
            [0.24, 17.98, 0.44],
            [0.38, 18.02, 0.02],
            [0.34, 17.96, -0.52],
            [0.18, 17.88, -0.88],
            [-0.18, 17.88, -0.88],
            [-0.34, 17.96, -0.52],
            [-0.38, 18.02, 0.02],
            [-0.24, 17.98, 0.44],
        ]),
    ]
    b.add_loft(
        helmet_sections,
        zone=ZONE_ARMOR, line_zone=ZONE_FEATURE, density=150.0,
        weight=0.88, line_weight=0.90, rib_step=1, ring_indices=[0, 1, 2, 3], edge_pts_per_m=8.0,
    )

    # Tall iconic GN-0000 Central Forehead Sensor Crest (broad chamfered crown ridge, see uploaded_media_0!)
    crest_poly = np.array([
        [0.0, 17.16, 1.18],
        [0.0, 18.42, 0.62],
        [0.0, 18.62, 0.22],
        [0.0, 18.22, -1.04],
        [0.0, 17.74, -1.26],
        [0.0, 17.56, -0.48],
        [0.0, 17.66, 0.50],
    ])
    crest_r = crest_poly.copy()
    crest_l = crest_poly.copy()
    crest_r[:, 0] = 0.26
    crest_l[:, 0] = -0.26
    crest_r[1:4, 0] = 0.16
    crest_l[1:4, 0] = -0.16
    b.add_loft(
        [crest_l, crest_r],
        closed_ring=True, cap_start=True, cap_end=True,
        zone=ZONE_FEATURE, line_zone=ZONE_FEATURE, density=185.0,
        weight=0.96, line_weight=0.98, rib_step=1, edge_pts_per_m=10.0,
    )
    cam_quad = np.array([
        [-0.14, 17.66, 0.96],
        [0.14, 17.66, 0.96],
        [0.12, 18.26, 0.72],
        [-0.12, 18.26, 0.72],
    ])
    b.add_polyline(cam_quad, closed=True, zone=ZONE_CONDENSER, weight=1.0, edge_pts_per_m=14.0)
    b.add_quad_surface(cam_quad[0], cam_quad[1], cam_quad[2], cam_quad[3], zone=ZONE_CONDENSER, density=290.0, weight=1.0)

    # Iconic Prominent Pentagonal Red Forehead Jewel Block (uploaded_media_0 centerpiece!)
    jewel_xy = np.array([
        [0.0, 0.26],
        [0.26, 0.22],
        [0.20, -0.28],
        [0.0, -0.38],
        [-0.20, -0.28],
        [-0.26, 0.22],
    ])
    b.add_beveled_plate(
        jewel_xy, depth=0.26, bevel=0.24,
        tf=make_transform((0.0, 17.16, 1.24), rx=-10.0),
        zone=ZONE_FEATURE, line_zone=ZONE_FEATURE, density=210.0, weight=1.0, line_weight=1.0, edge_pts_per_m=14.0,
    )

    # OUTER WHITE V-FIN — Sleek razor-sharp lower wide V-blades (~27 deg, framing the brow!)
    vfin_outer = [
        np.array([[0.18, 17.06, 1.26], [0.18, 16.88, 1.32], [0.18, 16.84, 1.18], [0.18, 17.00, 1.14]]),
        np.array([[0.82, 17.34, 1.06], [0.84, 17.18, 1.13], [0.80, 17.14, 0.99], [0.78, 17.28, 0.95]]),
        np.array([[1.54, 17.72, 0.78], [1.57, 17.60, 0.84], [1.52, 17.56, 0.72], [1.50, 17.67, 0.69]]),
        np.array([[2.14, 18.08, 0.50], [2.16, 18.00, 0.54], [2.13, 17.98, 0.46], [2.12, 18.04, 0.44]]),
    ]
    b.add_loft(
        vfin_outer, closed_ring=True, cap_start=True, cap_end=True,
        zone=ZONE_FEATURE, line_zone=ZONE_FEATURE, density=235.0,
        weight=1.0, line_weight=1.0, rib_step=1, ring_indices=[0, 2, 3], mirror=True, edge_pts_per_m=15.0,
    )

    # INNER TALL VERTICAL GOLD V-FIN — THE #1 GN-0000 HEAD SIGNATURE!
    # Look at uploaded_media_0 & uploaded_media_1: two razor-tall steep prongs rising ~74 deg
    # right beside the central crest, towering well above the helmet dome!
    vfin_inner = [
        np.array([[0.22, 17.32, 1.20], [0.28, 17.22, 1.22], [0.26, 17.18, 1.08], [0.20, 17.28, 1.06]]),
        np.array([[0.46, 17.96, 1.04], [0.54, 17.88, 1.06], [0.50, 17.84, 0.94], [0.44, 17.92, 0.92]]),
        np.array([[0.68, 18.72, 0.84], [0.74, 18.66, 0.86], [0.71, 18.62, 0.76], [0.66, 18.68, 0.74]]),
        np.array([[0.86, 19.48, 0.62], [0.90, 19.44, 0.64], [0.88, 19.42, 0.58], [0.85, 19.46, 0.57]]),
    ]
    b.add_loft(
        vfin_inner, closed_ring=True, cap_start=True, cap_end=True,
        zone=ZONE_FEATURE, line_zone=ZONE_FEATURE, density=240.0,
        weight=1.0, line_weight=1.0, rib_step=1, ring_indices=[0, 2, 3], mirror=True, edge_pts_per_m=16.0,
    )

    # Pointed Swept-Back Side Helmet Ear-Wings (clearly visible in uploaded_media_0 & 1!)
    ear_fin_sections = [
        np.array([[0.84, 17.34, 0.22], [0.92, 17.08, 0.16], [0.86, 16.92, -0.36], [0.76, 17.26, -0.32]]),
        np.array([[1.22, 17.78, -0.06], [1.28, 17.56, -0.10], [1.20, 17.42, -0.52], [1.14, 17.72, -0.46]]),
        np.array([[1.50, 18.18, -0.28], [1.53, 18.08, -0.30], [1.49, 18.02, -0.48], [1.47, 18.14, -0.44]]),
    ]
    b.add_loft(
        ear_fin_sections, closed_ring=True, cap_start=True, cap_end=True,
        zone=ZONE_ARMOR, line_zone=ZONE_FEATURE, density=160.0,
        weight=0.92, line_weight=0.96, rib_step=1, ring_indices=[0, 1, 2], mirror=True, edge_pts_per_m=10.0,
    )

    # Sculpted Gundam Face Mask, Slanted Fierce Dual Eyes & Pointed Chin Guard
    face_sections = [
        np.array([[0.16, 15.84, 1.04], [0.0, 15.76, 1.18], [-0.16, 15.84, 1.04], [-0.28, 15.90, 0.60], [0.28, 15.90, 0.60]]),
        np.array([[0.38, 16.26, 1.00], [0.0, 16.22, 1.20], [-0.38, 16.26, 1.00], [-0.46, 16.28, 0.54], [0.46, 16.28, 0.54]]),
        np.array([[0.48, 16.60, 0.94], [0.0, 16.58, 1.12], [-0.48, 16.60, 0.94], [-0.52, 16.62, 0.50], [0.52, 16.62, 0.50]]),
        np.array([[0.56, 16.90, 0.88], [0.0, 16.88, 1.02], [-0.56, 16.90, 0.88], [-0.58, 16.90, 0.48], [0.58, 16.90, 0.48]]),
    ]
    b.add_loft(
        face_sections,
        zone=ZONE_ARMOR, line_zone=ZONE_FEATURE, density=175.0,
        weight=0.88, line_weight=0.92, rib_step=1, ring_indices=[0, 1, 2], edge_pts_per_m=11.0,
    )
    # Fierce slanted optical eyes
    eye_quad = np.array([
        [0.10, 16.62, 1.06],
        [0.48, 16.72, 0.95],
        [0.50, 16.84, 0.92],
        [0.12, 16.76, 1.02],
    ])
    b.add_polyline(eye_quad, closed=True, zone=ZONE_CONDENSER, weight=1.0, mirror=True, edge_pts_per_m=18.0)
    b.add_quad_surface(eye_quad[0], eye_quad[1], eye_quad[2], eye_quad[3], zone=ZONE_CONDENSER, density=360.0, weight=1.0, mirror=True)
    # Mask twin vent slits
    for vy in (16.14, 16.30):
        b.add_line([0.07, vy, 1.14], [0.25, vy + 0.03, 1.06], zone=ZONE_FEATURE, weight=0.92, mirror=True, edge_pts_per_m=10.0)

    # Sharp Downward-Swept 00 Cheek Blades (framing jawline dramatically — see uploaded_media_0 & 3!)
    cheek_poly = np.array([
        [0.58, 16.92, 1.02],
        [0.84, 16.88, 0.42],
        [0.86, 16.26, 0.22],
        [0.64, 15.66, 0.84],
        [0.46, 16.04, 1.08],
    ])
    cheek_in = cheek_poly.copy()
    cheek_in[:, 0] -= 0.14
    b.add_loft(
        [cheek_in, cheek_poly], closed_ring=True, cap_start=True, cap_end=True,
        zone=ZONE_ARMOR, line_zone=ZONE_FEATURE, density=160.0,
        weight=0.90, line_weight=0.96, rib_step=1, mirror=True, edge_pts_per_m=10.0,
    )
    # Circular Ear GN Condensers
    b.add_condenser_disk(
        radius=0.28, thickness=0.16,
        tf=make_transform((0.92, 16.58, 0.06), ry=90.0),
        mirror=True, density=190.0,
    )

    # =========================================================================
    # 2. SCULPTED GN-0000 TORSO, SHIELD-PROW CHEST, GN CORE & CLAVICLE FINS
    # =========================================================================
    collar_ring = [
        np.array([[0.72, 14.94, 1.04], [1.14, 15.02, 0.22], [1.06, 15.04, -0.78], [0.0, 15.08, -1.04],
                  [-1.06, 15.04, -0.78], [-1.14, 15.02, 0.22], [-0.72, 14.94, 1.04]]),
        np.array([[0.62, 15.52, 0.92], [0.98, 15.62, 0.18], [0.92, 15.70, -0.74], [0.0, 15.76, -0.96],
                  [-0.92, 15.70, -0.74], [-0.98, 15.62, 0.18], [-0.62, 15.52, 0.92]]),
    ]
    b.add_loft(
        collar_ring, closed_ring=False, cap_start=False, cap_end=False,
        zone=ZONE_ARMOR, line_zone=ZONE_FEATURE, density=110.0, weight=0.84, line_weight=0.88, edge_pts_per_m=6.0,
    )

    # Central Angular Shield-Prow Sternum (distinctive GN-0000 lower-V chest block, uploaded_media_1!)
    sternum_sections = [
        np.array([[0.42, 12.26, 0.96], [0.0, 12.16, 1.18], [-0.42, 12.26, 0.96], [-0.54, 12.34, -0.78], [0.54, 12.34, -0.78]]),
        np.array([[0.70, 13.38, 1.48], [0.0, 13.30, 1.72], [-0.70, 13.38, 1.48], [-0.74, 13.42, -1.04], [0.74, 13.42, -1.04]]),
        np.array([[0.82, 14.34, 1.56], [0.0, 14.30, 1.74], [-0.82, 14.34, 1.56], [-0.84, 14.36, -1.16], [0.84, 14.36, -1.16]]),
        np.array([[0.74, 15.16, 1.24], [0.0, 15.14, 1.38], [-0.74, 15.16, 1.24], [-0.78, 15.16, -1.04], [0.78, 15.16, -1.04]]),
    ]
    b.add_loft(
        sternum_sections,
        zone=ZONE_ARMOR, line_zone=ZONE_FEATURE, density=105.0, weight=0.86, line_weight=0.90,
        rib_step=1, ring_indices=[0, 1, 2, 3], edge_pts_per_m=6.5,
    )

    # Integrated Circular Chest GN Condenser Core (flush & refined inside sternum prow!)
    b.add_condenser_disk(
        radius=0.52, thickness=0.22,
        tf=make_transform((0.0, 14.36, 1.66), rx=-12.0),
        mirror=False, density=250.0,
    )
    bezel = circle_profile(0.64, 8, "z")
    b.add_polyline(
        apply_tf(bezel, make_transform((0.0, 14.36, 1.62), rx=-12.0)),
        closed=True, zone=ZONE_FEATURE, weight=0.96, edge_pts_per_m=10.0,
    )

    # Left & Right Slanted Chest Armor Blocks (muscular V-taper matching uploaded_media_0 & 1!)
    chest_side = [
        np.array([[0.52, 12.82, 1.12], [1.34, 13.06, 0.80], [1.56, 13.16, -0.32], [1.22, 13.08, -1.06], [0.52, 12.96, -1.14]]),
        np.array([[0.74, 13.92, 1.60], [2.04, 14.08, 1.14], [2.24, 14.16, -0.16], [1.80, 14.12, -1.14], [0.74, 14.06, -1.24]]),
        np.array([[0.74, 14.86, 1.44], [2.24, 15.04, 0.84], [2.36, 15.08, -0.22], [1.90, 15.02, -1.10], [0.74, 14.98, -1.18]]),
        np.array([[0.68, 15.26, 0.94], [1.92, 15.44, 0.42], [2.00, 15.42, -0.38], [1.56, 15.36, -1.04], [0.68, 15.28, -1.06]]),
    ]
    b.add_loft(
        chest_side,
        zone=ZONE_ARMOR, line_zone=ZONE_FEATURE, density=100.0,
        weight=0.86, line_weight=0.90, rib_step=1, ring_indices=[0, 1, 2, 3], mirror=True, edge_pts_per_m=6.5,
    )

    # Sharp Horizontal-Slanted Chest Intake Vents (prominent gold/yellow vent slot in uploaded_media_0 & 1!)
    vent_frame = np.array([
        [0.86, 13.52, 1.54],
        [1.86, 13.68, 1.18],
        [1.94, 14.18, 1.12],
        [0.88, 14.04, 1.52],
    ])
    b.add_polyline(vent_frame, closed=True, zone=ZONE_FEATURE, weight=0.96, mirror=True, edge_pts_per_m=8.0)
    for frac in (0.33, 0.66):
        p_l = vent_frame[0] * (1.0 - frac) + vent_frame[3] * frac
        p_r = vent_frame[1] * (1.0 - frac) + vent_frame[2] * frac
        b.add_line(p_l, p_r, zone=ZONE_FEATURE, weight=0.92, mirror=True, edge_pts_per_m=8.0)

    # Sleek Twin Clavicle Collar Fins (see uploaded_media_0 & 3: crisp angled upward blades flanking neck!)
    clavicle_sections = [
        np.array([[0.82, 14.88, 1.32], [1.02, 14.84, 1.22], [0.98, 14.76, 1.08], [0.80, 14.80, 1.16]]),
        np.array([[1.22, 15.52, 1.06], [1.38, 15.44, 0.98], [1.34, 15.38, 0.88], [1.18, 15.46, 0.94]]),
        np.array([[1.58, 16.04, 0.82], [1.66, 15.98, 0.76], [1.63, 15.93, 0.70], [1.56, 15.99, 0.74]]),
    ]
    b.add_loft(
        clavicle_sections,
        zone=ZONE_FEATURE, line_zone=ZONE_FEATURE, density=170.0,
        weight=0.96, line_weight=0.98, rib_step=1, ring_indices=[0, 1, 2], mirror=True, edge_pts_per_m=10.0,
    )

    # Narrow Athletic Segmented Waist (tapered muscular red/dark core in uploaded_media_1!)
    waist_sections = [
        octagon_profile(1.20, 0.90, bevel=0.36, z_shift=0.06) + [0.0, 11.12, 0.0],
        octagon_profile(0.98, 0.82, bevel=0.38, z_shift=0.10) + [0.0, 11.70, 0.0],
        octagon_profile(1.08, 0.88, bevel=0.36, z_shift=0.12) + [0.0, 12.26, 0.0],
        octagon_profile(1.24, 0.94, bevel=0.36, z_shift=0.12) + [0.0, 12.80, 0.0],
    ]
    b.add_loft(
        waist_sections,
        zone=ZONE_FRAME, line_zone=ZONE_ARMOR, density=82.0,
        weight=0.70, line_weight=0.78, rib_step=1, ring_indices=[0, 1, 2, 3], edge_pts_per_m=5.0,
    )

    # =========================================================================
    # 3. BACKPACK & ICONIC GN-0000 TWIN GN DRIVE SHOULDER BINDERS!
    #    Directly modeled after uploaded_media_0, uploaded_media_1 & uploaded_media_7:
    #    - Massive sweeping blue angular shoulder-binder shields framing upper torso
    #    - Razor-sharp white conical GN Drives mounted on the outer-upper face of
    #      each binder, pointing outward & slightly upward-back!
    # =========================================================================
    bp_sections = [
        octagon_profile(1.16, 0.62, bevel=0.35) + [0.0, 13.08, -1.42],
        octagon_profile(1.30, 0.76, bevel=0.32) + [0.0, 14.32, -1.56],
        octagon_profile(1.08, 0.62, bevel=0.35) + [0.0, 15.26, -1.40],
    ]
    b.add_loft(
        bp_sections,
        zone=ZONE_ARMOR, line_zone=ZONE_ARMOR, density=75.0,
        weight=0.74, line_weight=0.78, rib_step=1, ring_indices=[0, 1, 2], edge_pts_per_m=4.5,
    )

    # Articulated Twin Drive Pylon Arm (connects backpack -> shoulder binder, mirrored!)
    pylon_sections = [
        octagon_profile(0.32, 0.34, bevel=0.3) @ rot_z(-14.0).T + [1.14, 14.72, -1.48],
        octagon_profile(0.34, 0.36, bevel=0.3) @ rot_z(-16.0).T + [2.25, 15.36, -1.40],
        octagon_profile(0.38, 0.42, bevel=0.3) @ rot_z(-12.0).T + [3.35, 15.68, -0.95],
        octagon_profile(0.46, 0.48, bevel=0.3) @ rot_z(-6.0).T + [4.06, 15.64, -0.35],
    ]
    b.add_loft(
        pylon_sections,
        zone=ZONE_FRAME, line_zone=ZONE_FEATURE, density=82.0,
        weight=0.78, line_weight=0.86, rib_step=2, ring_indices=[0, 1, 2, 3], mirror=True, edge_pts_per_m=5.0,
    )

    # 3a. MASSIVE SWEEPING ANGULAR SHOULDER BINDER SHIELD (the iconic wide wings in uploaded_media_0 & 1!)
    # Tilted heroically outward & slightly forward-curved to cradle the upper arms & mount the GN Drive!
    binder_tf = make_transform((4.16, 15.26, -0.18), rx=4.0, ry=-10.0, rz=-24.0)
    binder_shield = [
        # Upper-inner bridge crest sweeping smoothly over the shoulder
        np.array([
            [-1.35, 1.38, 1.05], [-0.40, 1.56, 1.18], [0.55, 1.36, 1.06],
            [0.55, 1.32, -1.06], [-0.40, 1.52, -1.18], [-1.35, 1.34, -1.05],
        ]),
        # Broad mid-wing housing (where the conical GN Drive mounts!)
        np.array([
            [-0.45, 0.25, 1.12], [0.35, 0.42, 1.32], [1.12, 0.16, 1.14],
            [1.12, 0.12, -1.14], [0.35, 0.38, -1.32], [-0.45, 0.20, -1.12],
        ]),
        # Swept lower-outer angular shield skirt tapering cleanly beside the bicep
        np.array([
            [0.25, -1.58, 0.88], [0.92, -1.46, 1.04], [1.38, -1.72, 0.84],
            [1.38, -1.76, -0.84], [0.92, -1.50, -1.04], [0.25, -1.62, -0.88],
        ]),
        # Sharp tapered lower tip of the binder shield
        np.array([
            [0.56, -2.36, 0.56], [0.96, -2.28, 0.68], [1.22, -2.44, 0.52],
            [1.22, -2.46, -0.52], [0.96, -2.30, -0.68], [0.56, -2.38, -0.56],
        ]),
    ]
    b.add_loft(
        binder_shield, tf=binder_tf,
        zone=ZONE_ARMOR, line_zone=ZONE_FEATURE, density=96.0,
        weight=0.88, line_weight=0.95, rib_step=1, ring_indices=[0, 1, 2, 3], mirror=True, edge_pts_per_m=6.5,
    )
    # Crisp armor crease line down center of binder face
    b.add_line(
        apply_tf(np.array([-0.40, 1.56, 1.18]), binder_tf),
        apply_tf(np.array([0.96, -2.28, 0.68]), binder_tf),
        zone=ZONE_FEATURE, weight=0.95, mirror=True, edge_pts_per_m=6.0,
    )

    # 3b. ICONIC CONICAL TWIN GN DRIVE MOUNTED ON OUTER-UPPER FACE OF EACH BINDER!
    # Look at uploaded_media_1 & uploaded_media_7: the sleek white pointed cone points
    # OUTWARD (+X), UPWARD (+Y), and slightly BACKWARD (-Z) right out of the binder!
    # In add_revolve, local +Z is the cone axis -> rotate local +Z toward (+X, +Y, -Z)!
    cone_tf = make_transform((4.82, 16.08, -0.36), rx=-15.0, ry=66.0, rz=18.0)
    # Local z = 0 is base embedded in binder, local z = +2.15 is sharp conical GN Drive tip!
    cone_profile_rz = [
        (1.04, -0.42),  # Embedded housing ring inside binder
        (1.14, 0.05),   # Base docking collar ring
        (1.12, 0.34),   # Slotted vent band base
        (1.00, 0.50),   # Step 1 mechanical ring
        (0.94, 0.82),   # Tapered cone lower body
        (0.74, 1.12),   # Step 2 iconic mid-cone groove!
        (0.70, 1.24),
        (0.38, 1.78),   # Upper sleek tapered nose cone
        (0.14, 2.08),   # Glowing apex ring
        (0.03, 2.18),   # Sharp GN Drive tip!
    ]
    b.add_revolve(
        cone_profile_rz, tf=cone_tf,
        segments=24, rib_step=3, ring_indices=[1, 2, 3, 5, 6, 8],
        zone=ZONE_GN_DRIVE, line_zone=ZONE_GN_DRIVE,
        density=135.0, weight=0.96, line_weight=1.0,
        mirror=True, edge_pts_per_m=8.5, cap_start=False, cap_end=True,
    )

    # Four dark recessed intake/exhaust vent slots around the base of each GN Drive cone (uploaded_media_1!)
    for ang in (0.0, 90.0, 180.0, 270.0):
        R_ang = rot_z(ang)
        slot_box = np.array([
            [1.04, -0.18, 0.12],
            [1.04, 0.18, 0.12],
            [0.86, 0.14, 0.96],
            [0.86, -0.14, 0.96],
        ]) @ R_ang.T
        slot_world = apply_tf(slot_box, cone_tf)
        b.add_polyline(slot_world, closed=True, zone=ZONE_FEATURE, weight=0.95, mirror=True, edge_pts_per_m=8.0)

    # Concentric glowing inner GN Drive energy rings inside cone
    for r_ring, z_ring in ((0.88, 0.58), (0.64, 1.24), (0.30, 1.98)):
        ring_pts = apply_tf(circle_profile(r_ring, 24, "z") + [0.0, 0.0, z_ring], cone_tf)
        b.add_polyline(ring_pts, closed=True, zone=ZONE_GN_DRIVE, weight=1.0, mirror=True, edge_pts_per_m=12.0)

    # =========================================================================
    # 4. SLEEK INNER SHOULDER PAULDRONS & ATHLETIC ARMS (Mirrored!)
    # =========================================================================
    # Compact blue inner shoulder armor cap sitting right between chest & outer binder (uploaded_media_1!)
    sh_tf = make_transform((2.58, 14.76, 0.06), rx=2.0, ry=4.0, rz=-10.0)
    pauldron_sections = [
        np.array([[-0.46, 0.56, 0.64], [-0.46, 0.68, -0.64], [-0.46, -0.46, -0.68], [-0.46, -0.46, 0.68]]),
        np.array([[0.28, 0.84, 0.76], [0.28, 0.88, -0.76], [0.30, -0.60, -0.80], [0.30, -0.60, 0.80]]),
        np.array([[0.98, 0.54, 0.66], [0.98, 0.56, -0.66], [1.00, -0.38, -0.68], [1.00, -0.38, 0.68]]),
    ]
    b.add_loft(
        pauldron_sections, tf=sh_tf,
        zone=ZONE_ARMOR, line_zone=ZONE_FEATURE, density=92.0,
        weight=0.84, line_weight=0.88, rib_step=1, ring_indices=[0, 1, 2], mirror=True, edge_pts_per_m=5.5,
    )

    # Upper Arm / Bicep
    uarm_tf = make_transform((2.92, 13.24, 0.04), rx=4.0, ry=0.0, rz=12.0)
    uarm_sections = [
        octagon_profile(0.50, 0.54, bevel=0.35) + [0.0, -1.28, 0.0],
        octagon_profile(0.60, 0.64, bevel=0.33) + [0.0, -0.10, 0.0],
        octagon_profile(0.58, 0.62, bevel=0.35) + [0.0, 0.94, 0.0],
    ]
    b.add_loft(
        uarm_sections, tf=uarm_tf,
        zone=ZONE_ARMOR, line_zone=ZONE_ARMOR, density=74.0,
        weight=0.76, line_weight=0.80, rib_step=2, ring_indices=[0, 1, 2], mirror=True, edge_pts_per_m=4.5,
    )

    # Elbow Joint + Circular Elbow GN Condenser (prominently visible in uploaded_media_1!)
    elbow_center = (3.22, 11.90, 0.16)
    b.add_loft(
        [
            circle_profile(0.38, 12, "y") + [elbow_center[0], elbow_center[1] - 0.34, elbow_center[2]],
            circle_profile(0.40, 12, "y") + [elbow_center[0], elbow_center[1] + 0.34, elbow_center[2]],
        ],
        zone=ZONE_FRAME, density=62.0, weight=0.60, line_weight=0.66, rib_step=3, mirror=True,
    )
    b.add_condenser_disk(
        radius=0.38, thickness=0.18,
        tf=make_transform((3.68, 11.90, 0.16), ry=90.0),
        mirror=True, density=185.0,
    )

    # Sculpted Forearm Gauntlet + Wrist GN Condenser (uploaded_media_1 clearly shows the round wrist/forearm condenser!)
    farm_tf = make_transform((3.48, 10.52, 0.56), rx=-16.0, ry=-8.0, rz=7.0)
    farm_sections = [
        octagon_profile(0.44, 0.50, bevel=0.34, z_shift=-0.04) + [0.0, -1.28, 0.0],
        np.array([
            [0.64, -0.18, 0.44], [0.34, -0.18, 0.66], [-0.34, -0.18, 0.66], [-0.56, -0.18, 0.38],
            [-0.56, -0.18, -0.42], [-0.28, -0.18, -0.70], [0.28, -0.18, -0.70], [0.76, -0.18, -0.12],
        ]),
        octagon_profile(0.62, 0.68, bevel=0.32, z_shift=-0.06) + [0.0, 0.98, 0.0],
        octagon_profile(0.46, 0.52, bevel=0.36, z_shift=-0.24) + [0.0, 1.44, 0.0],
    ]
    b.add_loft(
        farm_sections, tf=farm_tf,
        zone=ZONE_ARMOR, line_zone=ZONE_ARMOR, density=80.0,
        weight=0.80, line_weight=0.84, rib_step=1, ring_indices=[0, 1, 2, 3], mirror=True, edge_pts_per_m=4.5,
    )
    # Circular Outer Forearm/Wrist GN Condenser (iconic in uploaded_media_1 & 2!)
    b.add_condenser_disk(
        radius=0.34, thickness=0.16,
        tf=make_transform((4.00, 9.95, 0.72), rx=-16.0, ry=82.0),
        mirror=True, density=175.0,
    )

    # Poised Manipulator Hand
    hand_tf = make_transform((3.62, 8.86, 0.90), rx=-22.0, ry=-12.0, rz=6.0)
    hand_sections = [
        octagon_profile(0.26, 0.34, bevel=0.30) + [0.0, -0.62, 0.10],
        octagon_profile(0.36, 0.42, bevel=0.32) + [0.0, -0.05, 0.02],
        octagon_profile(0.32, 0.36, bevel=0.34) + [0.0, 0.44, 0.0],
    ]
    b.add_loft(
        hand_sections, tf=hand_tf,
        zone=ZONE_ARMOR, line_zone=ZONE_FEATURE, density=88.0,
        weight=0.76, line_weight=0.82, rib_step=2, ring_indices=[0, 1, 2], mirror=True, edge_pts_per_m=5.0,
    )

    # =========================================================================
    # 5. SIGNATURE SLEEK GN-0000 V-CHEVRON WAIST BELT, PELVIS & REAR SABERS
    #    (Look at uploaded_media_1: ultra-clean minimal V-front belt — NO boxy
    #     traditional UC skirts — exposing athletic upper thighs!)
    # =========================================================================
    pelvis_sections = [
        np.array([[0.34, 9.52, 0.56], [0.0, 9.44, 0.86], [-0.34, 9.52, 0.56], [-0.42, 9.56, -0.68], [0.42, 9.56, -0.68]]),
        np.array([[0.56, 10.34, 0.98], [0.0, 10.22, 1.30], [-0.56, 10.34, 0.98], [-0.66, 10.36, -0.96], [0.66, 10.36, -0.96]]),
        np.array([[0.54, 11.16, 0.94], [0.0, 11.20, 1.22], [-0.54, 11.16, 0.94], [-0.72, 11.12, -0.98], [0.72, 11.12, -0.98]]),
    ]
    b.add_loft(
        pelvis_sections,
        zone=ZONE_ARMOR, line_zone=ZONE_FEATURE, density=88.0,
        weight=0.84, line_weight=0.88, rib_step=1, ring_indices=[0, 1, 2], edge_pts_per_m=5.5,
    )

    # Iconic GN-0000 Sleek Slanted Front Waist Belt Bars (slim angled V-chevron framing hips!)
    belt_sections = [
        np.array([[0.36, 10.72, 1.18], [0.36, 10.30, 1.24], [0.36, 10.28, 0.90], [0.36, 10.70, 0.86]]),
        np.array([[1.22, 11.02, 0.98], [1.26, 10.58, 1.04], [1.22, 10.54, 0.72], [1.18, 10.98, 0.68]]),
        np.array([[1.86, 11.20, 0.58], [1.90, 10.76, 0.64], [1.84, 10.72, 0.34], [1.80, 11.16, 0.30]]),
    ]
    b.add_loft(
        belt_sections, closed_ring=True, cap_start=True, cap_end=True,
        zone=ZONE_ARMOR, line_zone=ZONE_FEATURE, density=92.0,
        weight=0.86, line_weight=0.92, rib_step=1, ring_indices=[0, 1, 2], mirror=True, edge_pts_per_m=6.0,
    )

    # Sleek Side Waist Armor Blocks (compact angular hip pods, uploaded_media_1!)
    sskirt_xy = np.array([
        [-0.56, 0.52],
        [0.64, 0.44],
        [0.72, -0.62],
        [-0.44, -0.74],
    ])
    b.add_beveled_plate(
        sskirt_xy, depth=0.30, bevel=0.18,
        tf=make_transform((1.94, 10.42, -0.10), rx=0.0, ry=90.0, rz=-12.0),
        zone=ZONE_ARMOR, line_zone=ZONE_FEATURE, density=78.0, weight=0.78, line_weight=0.84, mirror=True, edge_pts_per_m=4.5,
    )

    # Rear Skirt Armor + Twin GN Beam Saber Hilts
    rskirt_xy = np.array([
        [0.24, 0.82],
        [1.46, 0.72],
        [1.58, -0.58],
        [0.32, -0.82],
    ])
    b.add_beveled_plate(
        rskirt_xy, depth=0.26, bevel=0.16,
        tf=make_transform((0.0, 10.20, -1.04), rx=16.0, ry=10.0),
        zone=ZONE_ARMOR, line_zone=ZONE_ARMOR, density=68.0, weight=0.72, line_weight=0.76, mirror=True, edge_pts_per_m=4.0,
    )
    saber_tf = make_transform((1.08, 10.74, -1.28), rx=26.0, ry=-12.0, rz=-28.0)
    b.add_revolve(
        [(0.10, -0.66), (0.13, -0.56), (0.13, 0.56), (0.09, 0.70)],
        tf=saber_tf, segments=10, rib_step=5, ring_indices=[0, 2, 3],
        zone=ZONE_FEATURE, line_zone=ZONE_FEATURE, density=90.0, weight=0.84, line_weight=0.86, mirror=True,
    )

    # =========================================================================
    # 6. LONG ATHLETIC LEGS, 00 KNEE ARMOR, CONDENSERS & POINTED WEDGE FEET
    #    (Matches uploaded_media_1 & uploaded_media_7 slender sculpted legs!)
    # =========================================================================
    thigh_tf = make_transform((1.44, 8.64, 0.12), rx=-4.0, ry=-8.0, rz=6.5)
    thigh_sections = [
        octagon_profile(0.62, 0.76, bevel=0.34, z_shift=0.06) + [0.0, -1.78, 0.0],
        np.array([
            [0.86, 0.0, 0.50], [0.46, 0.0, 1.02], [-0.46, 0.0, 1.02], [-0.82, 0.0, 0.48],
            [-0.80, 0.0, -0.54], [-0.44, 0.0, -0.88], [0.44, 0.0, -0.88], [0.84, 0.0, -0.52],
        ]),
        octagon_profile(0.88, 0.96, bevel=0.32, z_shift=0.02) + [0.0, 1.56, 0.0],
        octagon_profile(0.70, 0.76, bevel=0.35) + [0.0, 2.02, 0.0],
    ]
    b.add_loft(
        thigh_sections, tf=thigh_tf,
        zone=ZONE_ARMOR, line_zone=ZONE_ARMOR, density=64.0,
        weight=0.78, line_weight=0.82, rib_step=1, ring_indices=[0, 1, 2, 3], mirror=True, edge_pts_per_m=4.2,
    )

    # Iconic GN-0000 Sculpted Knee Armor + Outer Circular Knee/Calf GN Condenser (uploaded_media_1!)
    knee_tf = make_transform((1.68, 6.66, 0.60), rx=-8.0, ry=-9.0, rz=5.5)
    knee_sections = [
        np.array([[0.40, -0.86, 0.36], [0.0, -0.98, 0.70], [-0.40, -0.86, 0.36], [-0.46, -0.76, -0.18], [0.46, -0.76, -0.18]]),
        np.array([[0.54, 0.04, 0.58], [0.0, 0.14, 0.98], [-0.54, 0.04, 0.58], [-0.58, 0.0, -0.22], [0.58, 0.0, -0.22]]),
        np.array([[0.34, 0.92, 0.44], [0.0, 1.18, 0.76], [-0.34, 0.92, 0.44], [-0.38, 0.80, -0.12], [0.38, 0.80, -0.12]]),
    ]
    b.add_loft(
        knee_sections, tf=knee_tf,
        zone=ZONE_ARMOR, line_zone=ZONE_FEATURE, density=92.0,
        weight=0.86, line_weight=0.92, rib_step=1, ring_indices=[0, 1, 2], mirror=True, edge_pts_per_m=6.0,
    )
    # Circular Outer Knee/Upper-Calf GN Condenser (prominent round green lens in uploaded_media_1 & 2!)
    b.add_condenser_disk(
        radius=0.46, thickness=0.22,
        tf=make_transform((2.38, 6.18, 0.14), ry=82.0),
        mirror=True, density=175.0,
    )

    # Athletic Lower Leg / Shin & Sculpted Flared Calf
    shin_tf = make_transform((1.94, 3.80, 0.06), rx=6.0, ry=-11.0, rz=5.0)
    shin_sections = [
        octagon_profile(0.46, 0.54, bevel=0.36, z_shift=0.06) + [0.0, -2.52, 0.0],
        octagon_profile(0.70, 0.88, bevel=0.32, z_shift=-0.04) + [0.0, -1.12, 0.0],
        np.array([
            [0.92, 0.68, 0.46], [0.40, 0.68, 1.02], [-0.40, 0.68, 1.02], [-0.86, 0.68, 0.46],
            [-0.88, 0.68, -0.72], [-0.48, 0.68, -1.24], [0.48, 0.68, -1.24], [0.94, 0.68, -0.70],
        ]),
        octagon_profile(0.78, 0.90, bevel=0.34, z_shift=-0.06) + [0.0, 2.35, 0.0],
    ]
    b.add_loft(
        shin_sections, tf=shin_tf,
        zone=ZONE_ARMOR, line_zone=ZONE_ARMOR, density=62.0,
        weight=0.78, line_weight=0.82, rib_step=1, ring_indices=[0, 1, 2, 3], mirror=True, edge_pts_per_m=4.2,
    )

    # Rear Calf Vernier Cowling
    calf_tf = make_transform((1.96, 4.42, -1.16), rx=-16.0, ry=-11.0, rz=5.0)
    b.add_loft(
        [
            octagon_profile(0.42, 0.34, bevel=0.3) + [0.0, -1.12, 0.0],
            octagon_profile(0.56, 0.44, bevel=0.3) + [0.0, 0.25, 0.0],
            octagon_profile(0.36, 0.28, bevel=0.3) + [0.0, 1.18, 0.0],
        ],
        tf=calf_tf, zone=ZONE_FRAME, line_zone=ZONE_ARMOR, density=60.0,
        weight=0.68, line_weight=0.74, rib_step=2, ring_indices=[0, 1, 2], mirror=True, edge_pts_per_m=3.5,
    )

    # Layered Ankle Guard + Circular Ankle GN Condenser
    ankle_tf = make_transform((2.14, 1.36, 0.14), rx=-10.0, ry=-14.0, rz=3.0)
    ankle_sections = [
        np.array([[0.62, -0.45, 0.60], [0.0, -0.52, 0.98], [-0.62, -0.45, 0.60], [-0.64, -0.42, -0.64], [0.64, -0.42, -0.64]]),
        np.array([[0.56, 0.46, 0.46], [0.0, 0.62, 0.74], [-0.56, 0.46, 0.46], [-0.56, 0.42, -0.56], [0.56, 0.42, -0.56]]),
    ]
    b.add_loft(
        ankle_sections, tf=ankle_tf,
        zone=ZONE_ARMOR, line_zone=ZONE_FEATURE, density=80.0,
        weight=0.78, line_weight=0.84, rib_step=1, ring_indices=[0, 1], mirror=True, edge_pts_per_m=5.0,
    )
    b.add_condenser_disk(
        radius=0.30, thickness=0.16,
        tf=make_transform((2.68, 1.36, 0.08), ry=76.0),
        mirror=True, density=155.0,
    )

    # Sleek 00 Gundam Pointed High-Heel Wedge Feet (uploaded_media_1!)
    foot_tf = make_transform((2.20, 0.50, 0.28), rx=4.0, ry=-15.0, rz=0.0)
    toe_sections = [
        np.array([[0.22, -0.44, 1.56], [0.0, -0.40, 1.74], [-0.22, -0.44, 1.56], [-0.18, -0.18, 1.42], [0.18, -0.18, 1.42]]),
        np.array([[0.54, -0.48, 0.74], [0.0, -0.48, 0.84], [-0.54, -0.48, 0.74], [-0.48, 0.22, 0.60], [0.48, 0.22, 0.60]]),
        np.array([[0.56, -0.34, -0.12], [0.0, -0.34, -0.12], [-0.56, -0.34, -0.12], [-0.48, 0.46, -0.05], [0.48, 0.46, -0.05]]),
    ]
    b.add_loft(
        toe_sections, tf=foot_tf,
        zone=ZONE_ARMOR, line_zone=ZONE_FEATURE, density=80.0,
        weight=0.78, line_weight=0.84, rib_step=1, ring_indices=[0, 1, 2], mirror=True, edge_pts_per_m=5.0,
    )
    heel_sections = [
        np.array([[0.42, -0.48, -0.36], [-0.42, -0.48, -0.36], [-0.36, 0.34, -0.28], [0.36, 0.34, -0.28]]),
        np.array([[0.32, -0.48, -1.12], [-0.32, -0.48, -1.12], [-0.26, 0.18, -0.98], [0.26, 0.18, -0.98]]),
    ]
    b.add_loft(
        heel_sections, tf=foot_tf,
        zone=ZONE_ARMOR, line_zone=ZONE_ARMOR, density=74.0,
        weight=0.75, line_weight=0.80, rib_step=1, ring_indices=[0, 1], mirror=True, edge_pts_per_m=4.5,
    )

    # =========================================================================
    # 7. STREAMLINED CONICAL GN DRIVE PARTICLE FLOW SEEDS
    #    Anchored tightly on the stepped cone & vent ring; WebGL shader advects
    #    them dynamically into graceful living Trans-AM GN particle streams!
    # =========================================================================
    n_emit = 760
    angles = b.rng.uniform(0.0, 2.0 * math.pi, size=n_emit)
    z_cone = b.rng.uniform(0.12, 2.16, size=n_emit)
    r_cone = np.interp(z_cone, [0.12, 0.82, 1.24, 2.16], [1.14, 0.94, 0.70, 0.06]) * b.rng.uniform(0.96, 1.06, size=n_emit)
    local_e = np.stack([np.cos(angles) * r_cone, np.sin(angles) * r_cone, z_cone], axis=-1)
    # Outward-and-axial flow normal for WebGL particle emitter advection!
    local_n = normalize(np.stack([np.cos(angles) * 0.52, np.sin(angles) * 0.52, np.full(n_emit, 0.86)], axis=-1))
    world_e = apply_tf(local_e, cone_tf)
    world_n = apply_rot(local_n, cone_tf)
    b._append_points(world_e, world_n, ZONE_GN_DRIVE, 0.92)
    world_em, world_nm = world_e.copy(), world_n.copy()
    world_em[:, 0] = -world_em[:, 0]
    world_nm[:, 0] = -world_nm[:, 0]
    b._append_points(world_em, world_nm, ZONE_GN_DRIVE, 0.92)

    return b


def export_binary(builder: HoloBuilder, out_path: Path, target_points: int = 22000) -> dict:
    p0 = np.stack(builder.line_p0, axis=0)
    p1 = np.stack(builder.line_p1, axis=0)
    l_zone = np.array(builder.line_zone, dtype=np.uint8)
    l_weight = np.clip(np.round(np.array(builder.line_weight) * 255.0), 0, 255).astype(np.uint8)

    pts = np.concatenate(builder.pts, axis=0)
    norms = normalize(np.concatenate(builder.norms, axis=0))
    p_zone = np.concatenate(builder.pt_zone, axis=0)
    p_weight = np.concatenate(builder.pt_weight, axis=0)

    seg_a = np.round(p0 * 50.0).astype(np.int32)
    seg_b = np.round(p1 * 50.0).astype(np.int32)
    keep_lines = []
    seen = set()
    for i in range(len(p0)):
        ka, kb = tuple(seg_a[i]), tuple(seg_b[i])
        key = (ka, kb) if ka <= kb else (kb, ka)
        if key not in seen:
            seen.add(key)
            keep_lines.append(i)
    keep_idx = np.array(keep_lines, dtype=np.int32)
    p0, p1, l_zone, l_weight = p0[keep_idx], p1[keep_idx], l_zone[keep_idx], l_weight[keep_idx]

    rng = np.random.default_rng(90000)
    if len(pts) > target_points:
        priority = np.where(p_zone >= ZONE_FEATURE, 1.85, np.where(p_zone == ZONE_ARMOR, 1.0, 0.72))
        priority *= np.where(pts[:, 1] > 15.2, 1.75, np.where(pts[:, 1] > 12.0, 1.28, 0.88))
        probs = priority / np.sum(priority)
        chosen = rng.choice(len(pts), size=target_points, replace=False, p=probs)
        pts, norms, p_zone, p_weight = pts[chosen], norms[chosen], p_zone[chosen], p_weight[chosen]

    y_min = float(min(pts[:, 1].min(), p0[:, 1].min(), p1[:, 1].min()))
    y_max = float(max(pts[:, 1].max(), p0[:, 1].max(), p1[:, 1].max()))
    center = np.array([0.0, 0.5 * (y_min + y_max), 0.0], dtype=np.float64)

    pts_c, p0_c, p1_c = pts - center, p0 - center, p1 - center
    max_abs = np.max(np.abs(np.concatenate([pts_c, p0_c, p1_c], axis=0)), axis=0)
    world_scale = float(max(max_abs[1], 1e-4))
    pts_w, p0_w, p1_w = pts_c / world_scale, p0_c / world_scale, p1_c / world_scale

    q_scale = np.maximum(np.max(np.abs(np.concatenate([pts_w, p0_w, p1_w], axis=0)), axis=0) * 1.005, 1e-4)

    def quant_pos(arr: np.ndarray) -> np.ndarray:
        return np.clip(np.round(arr / q_scale[None, :] * 32767.0), -32767, 32767).astype("<i2")

    line_vert_count = len(p0_w) * 2
    line_pos_q = np.empty((line_vert_count, 3), dtype="<i2")
    line_pos_q[0::2] = quant_pos(p0_w)
    line_pos_q[1::2] = quant_pos(p1_w)

    line_dtype = np.dtype([("x", "<i2"), ("y", "<i2"), ("z", "<i2"), ("zone", "u1"), ("weight", "u1")])
    line_buf = np.empty(line_vert_count, dtype=line_dtype)
    line_buf["x"] = line_pos_q[:, 0]
    line_buf["y"] = line_pos_q[:, 1]
    line_buf["z"] = line_pos_q[:, 2]
    line_buf["zone"][0::2] = l_zone
    line_buf["zone"][1::2] = l_zone
    line_buf["weight"][0::2] = l_weight
    line_buf["weight"][1::2] = l_weight

    pt_pos_q = quant_pos(pts_w)
    pt_nrm_q = np.clip(np.round(norms * 127.0), -127, 127).astype(np.int8)
    pt_w_q = np.clip(np.round(p_weight * 255.0), 0, 255).astype(np.uint8)
    pt_seed = rng.integers(0, 256, size=len(pts_w), dtype=np.uint8)

    pt_dtype = np.dtype([
        ("x", "<i2"), ("y", "<i2"), ("z", "<i2"),
        ("nx", "i1"), ("ny", "i1"), ("nz", "i1"),
        ("zone", "u1"), ("weight", "u1"), ("seed", "u1"),
    ])
    pt_buf = np.empty(len(pts_w), dtype=pt_dtype)
    pt_buf["x"], pt_buf["y"], pt_buf["z"] = pt_pos_q[:, 0], pt_pos_q[:, 1], pt_pos_q[:, 2]
    pt_buf["nx"], pt_buf["ny"], pt_buf["nz"] = pt_nrm_q[:, 0], pt_nrm_q[:, 1], pt_nrm_q[:, 2]
    pt_buf["zone"], pt_buf["weight"], pt_buf["seed"] = p_zone, pt_w_q, pt_seed

    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        "<4sIIIfffI",
        b"GN00", 1, int(line_vert_count), int(len(pts_w)),
        float(q_scale[0]), float(q_scale[1]), float(q_scale[2]), 0,
    )
    out_path.write_bytes(header + line_buf.tobytes() + pt_buf.tobytes())

    return {
        "line_segments": len(p0_w),
        "line_vertices": line_vert_count,
        "points": len(pts_w),
        "bytes": out_path.stat().st_size,
        "q_scale": q_scale.tolist(),
        "p0_w": p0_w,
        "p1_w": p1_w,
        "l_zone": l_zone,
        "pts_w": pts_w,
        "p_zone": p_zone,
    }


def render_preview(data: dict, preview_path: Path):
    from PIL import Image, ImageDraw

    W, H = 1600, 1200
    PW, PH = W // 2, H // 2
    img = Image.new("RGB", (W, H), (6, 8, 15))

    views = [
        ("FRONT FULL BODY", (0.0, 0.02, 3.10), (0.0, 0.0, 0.0), 38.0, (0, 0)),
        ("3/4 HERO BUST (REF MATCH)", (0.62, 0.62, 1.46), (0.0, 0.56, 0.0), 36.0, (PW, 0)),
        ("3/4 FULL BODY (REF MATCH)", (-1.22, 0.16, 2.76), (0.0, 0.02, 0.0), 38.0, (0, PH)),
        ("REAR-3/4 TWIN DRIVE CONES", (1.95, 0.42, -1.95), (0.0, 0.22, 0.0), 38.0, (PW, PH)),
    ]

    p0, p1, lz = data["p0_w"], data["p1_w"], data["l_zone"]
    pts, pz = data["pts_w"], data["p_zone"]

    zone_colors = {
        ZONE_FRAME: np.array([150, 46, 108], dtype=np.float32),
        ZONE_ARMOR: np.array([235, 68, 152], dtype=np.float32),
        ZONE_FEATURE: np.array([255, 160, 212], dtype=np.float32),
        ZONE_CONDENSER: np.array([255, 228, 245], dtype=np.float32),
        ZONE_GN_DRIVE: np.array([255, 114, 192], dtype=np.float32),
    }

    for title, eye, target, fov_deg, (ox, oy) in views:
        buf = np.zeros((PH, PW, 3), dtype=np.float32)
        buf[:, :, 0], buf[:, :, 1], buf[:, :, 2] = 6.0, 8.0, 15.0

        eye_v = np.array(eye, dtype=np.float64)
        tgt_v = np.array(target, dtype=np.float64)
        fwd = normalize(tgt_v - eye_v)
        right = normalize(np.cross(fwd, np.array([0.0, 1.0, 0.0])))
        up = np.cross(right, fwd)
        f = 0.5 * PH / math.tan(math.radians(fov_deg * 0.5))

        def project(arr: np.ndarray):
            rel = arr - eye_v[None, :]
            cx, cy, cz = rel @ right, rel @ up, rel @ fwd
            valid = cz > 0.12
            cz_safe = np.maximum(cz, 0.12)
            return PW * 0.5 + (cx / cz_safe) * f, PH * 0.5 - (cy / cz_safe) * f, cz, valid

        px, py, pz_depth, pvalid = project(pts)
        dmin, dmax = float(np.percentile(pz_depth[pvalid], 5)), float(np.percentile(pz_depth[pvalid], 95))
        depth_fade = np.clip(1.0 - (pz_depth - dmin) / max(dmax - dmin, 0.25) * 0.65, 0.22, 1.0)

        ix, iy = np.round(px).astype(np.int32), np.round(py).astype(np.int32)
        inb = pvalid & (ix >= 1) & (ix < PW - 1) & (iy >= 1) & (iy < PH - 1)
        for z_id, col in zone_colors.items():
            mask = inb & (pz == z_id)
            if not np.any(mask):
                continue
            xs, ys, df = ix[mask], iy[mask], depth_fade[mask]
            add = col[None, :] * (df[:, None] * (0.42 if z_id <= ZONE_ARMOR else 0.72))
            np.add.at(buf, (ys, xs), add)
            if z_id >= ZONE_FEATURE:
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    np.add.at(buf, (ys + dy, xs + dx), add * 0.34)

        panel = Image.fromarray(np.clip(buf, 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(panel, "RGBA")

        x0, y0, z0, v0 = project(p0)
        x1, y1, z1, v1 = project(p1)
        for i in range(len(p0)):
            if not (v0[i] and v1[i]):
                continue
            zm = 0.5 * (z0[i] + z1[i])
            df = max(0.18, min(1.0, 1.0 - (zm - dmin) / max(dmax - dmin, 0.25) * 0.68))
            c = zone_colors[int(lz[i])]
            alpha = int(min(255, (168 if lz[i] >= ZONE_FEATURE else 96) * df))
            draw.line([(x0[i], y0[i]), (x1[i], y1[i])], fill=(int(c[0]), int(c[1]), int(c[2]), alpha), width=1)

        draw.rectangle([(0, 0), (PW - 1, PH - 1)], outline=(84, 52, 92, 220), width=1)
        draw.text((16, 14), f"GN-0000 00 GUNDAM · {title}", fill=(255, 192, 228, 240))
        img.paste(panel, (ox, oy))

    preview_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(preview_path)


def main():
    parser = argparse.ArgumentParser(description="Build GN-0000 00 Gundam hologram binary asset")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output .bin asset path")
    parser.add_argument("--points", type=int, default=22000, help="Target surface particle count")
    parser.add_argument("--preview", type=Path, default=None, help="Optional PNG preview output path")
    args = parser.parse_args()

    builder = build_gn0000()
    info = export_binary(builder, args.out, target_points=args.points)
    print(
        f"Built {args.out}: {info['line_segments']} lines ({info['line_vertices']} verts), "
        f"{info['points']} particles, {info['bytes'] / 1024:.1f} KB"
    )
    if args.preview:
        render_preview(info, args.preview)
        print(f"Saved preview sheet: {args.preview}")


if __name__ == "__main__":
    main()
