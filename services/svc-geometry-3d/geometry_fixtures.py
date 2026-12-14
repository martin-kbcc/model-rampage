from __future__ import annotations

import io
import math
import numpy as np
from PIL import Image


def build_metric_3d_bay_png(*, width: int = 640, height: int = 480, fov_x_deg: float = 62.0) -> bytes:
    """
    Analytically ray-traces a metric 3D room (640x480, FoV_x=62 deg) with full floor contact & ray-cast shadows:
      - Floor plane:     Y = +0.90 m (100% visible contact from Z = 2.00 m to 4.80 m)
      - Ceiling plane:   Y = -1.45 m
      - Left/Right wall: X = -1.90 m / +1.90 m
      - Back wall:       Z =  4.80 m
      - Foreground crate A (left-front): X in [-0.95, -0.15], Y in [0.15, 0.90], Z in [2.25, 2.85] (center px ~(189, 364))
      - Midground cabinet B (right-mid): X in [ 0.35,  1.35], Y in [-0.05, 0.90], Z in [3.35, 4.00] (center px ~(455, 310))
    """
    fx = (width * 0.5) / math.tan(math.radians(fov_x_deg) * 0.5)
    fy = fx
    cx, cy = (width - 1) * 0.5, (height - 1) * 0.5

    vv, uu = np.mgrid[0:height, 0:width].astype(np.float32)
    dx = (uu - cx) / fx
    dy = (vv - cy) / fy
    dz = np.ones_like(dx)
    inv_len = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz)
    rd = np.stack([dx * inv_len, dy * inv_len, dz * inv_len], axis=-1)

    best_t = np.full((height, width), np.inf, dtype=np.float32)
    normals = np.zeros((height, width, 3), dtype=np.float32)
    albedo = np.zeros((height, width, 3), dtype=np.float32)

    def _update_hit(
        t_cand: np.ndarray,
        valid: np.ndarray,
        n_vec: tuple[float, float, float],
        col_fn,
    ) -> None:
        nonlocal best_t, normals, albedo
        hit = valid & (t_cand > 0.1) & (t_cand < best_t)
        if not np.any(hit):
            return
        best_t[hit] = t_cand[hit]
        normals[hit] = np.array(n_vec, dtype=np.float32)
        pts = rd[hit] * t_cand[hit, None]
        albedo[hit] = col_fn(pts)

    # 1. Floor (Y = +0.90 m, normal = (0, -1, 0)) with 0.40m metric tiles
    with np.errstate(divide="ignore"):
        t_floor = 0.90 / np.where(np.abs(rd[..., 1]) > 1e-6, rd[..., 1], -1.0)
    p_fl = rd * t_floor[..., None]
    v_floor = (rd[..., 1] > 0) & (np.abs(p_fl[..., 0]) <= 1.905) & (p_fl[..., 2] <= 4.805)

    def _floor_color(pts: np.ndarray) -> np.ndarray:
        tx = np.floor(pts[:, 0] / 0.40)
        tz = np.floor(pts[:, 2] / 0.40)
        checker = ((tx + tz) % 2 == 0).astype(np.float32)
        gx = np.abs((pts[:, 0] / 0.40) - np.round(pts[:, 0] / 0.40))
        gz = np.abs((pts[:, 2] / 0.40) - np.round(pts[:, 2] / 0.40))
        grout = ((gx < 0.025) | (gz < 0.025)).astype(np.float32)
        c_light = np.array([178.0, 162.0, 140.0], dtype=np.float32)
        c_dark = np.array([128.0, 114.0, 98.0], dtype=np.float32)
        col = checker[:, None] * c_light + (1.0 - checker[:, None]) * c_dark
        return col * (1.0 - 0.35 * grout[:, None])

    _update_hit(t_floor, v_floor, (0.0, -1.0, 0.0), _floor_color)

    # 2. Ceiling (Y = -1.45 m, normal = (0, +1, 0))
    with np.errstate(divide="ignore"):
        t_ceil = -1.45 / np.where(np.abs(rd[..., 1]) > 1e-6, rd[..., 1], 1.0)
    p_ce = rd * t_ceil[..., None]
    v_ceil = (rd[..., 1] < 0) & (np.abs(p_ce[..., 0]) <= 1.905) & (p_ce[..., 2] <= 4.805)

    def _ceil_color(pts: np.ndarray) -> np.ndarray:
        panel = ((np.abs(pts[:, 0]) < 0.35) & ((np.floor(pts[:, 2] / 1.1) % 2) == 1)).astype(np.float32)
        base_c = np.array([214.0, 218.0, 224.0], dtype=np.float32)
        lamp_c = np.array([252.0, 252.0, 246.0], dtype=np.float32)
        return panel[:, None] * lamp_c + (1.0 - panel[:, None]) * base_c

    _update_hit(t_ceil, v_ceil, (0.0, 1.0, 0.0), _ceil_color)

    # 3. Left Wall (X = -1.90 m, normal = (+1, 0, 0))
    with np.errstate(divide="ignore"):
        t_lw = -1.90 / np.where(np.abs(rd[..., 0]) > 1e-6, rd[..., 0], 1.0)
    p_lw = rd * t_lw[..., None]
    v_lw = (rd[..., 0] < 0) & (p_lw[..., 1] >= -1.455) & (p_lw[..., 1] <= 0.905) & (p_lw[..., 2] <= 4.805)

    def _left_wall_color(pts: np.ndarray) -> np.ndarray:
        lower = (pts[:, 1] > 0.15).astype(np.float32)
        rib = 0.04 * np.sin(pts[:, 2] * 14.0)
        upper_c = np.array([196.0, 206.0, 214.0], dtype=np.float32)
        lower_c = np.array([132.0, 148.0, 164.0], dtype=np.float32)
        col = lower[:, None] * lower_c + (1.0 - lower[:, None]) * upper_c
        return col * (1.0 + rib[:, None])

    _update_hit(t_lw, v_lw, (1.0, 0.0, 0.0), _left_wall_color)

    # 4. Right Wall (X = +1.90 m, normal = (-1, 0, 0))
    with np.errstate(divide="ignore"):
        t_rw = 1.90 / np.where(np.abs(rd[..., 0]) > 1e-6, rd[..., 0], -1.0)
    p_rw = rd * t_rw[..., None]
    v_rw = (rd[..., 0] > 0) & (p_rw[..., 1] >= -1.455) & (p_rw[..., 1] <= 0.905) & (p_rw[..., 2] <= 4.805)

    def _right_wall_color(pts: np.ndarray) -> np.ndarray:
        lower = (pts[:, 1] > 0.15).astype(np.float32)
        rib = 0.04 * np.sin(pts[:, 2] * 14.0)
        upper_c = np.array([208.0, 202.0, 192.0], dtype=np.float32)
        lower_c = np.array([148.0, 138.0, 126.0], dtype=np.float32)
        col = lower[:, None] * lower_c + (1.0 - lower[:, None]) * upper_c
        return col * (1.0 + rib[:, None])

    _update_hit(t_rw, v_rw, (-1.0, 0.0, 0.0), _right_wall_color)

    # 5. Back Wall (Z = 4.80 m, normal = (0, 0, -1))
    t_bw = 4.80 / np.maximum(rd[..., 2], 1e-6)
    p_bw = rd * t_bw[..., None]
    v_bw = (np.abs(p_bw[..., 0]) <= 1.905) & (p_bw[..., 1] >= -1.455) & (p_bw[..., 1] <= 0.905)

    def _back_wall_color(pts: np.ndarray) -> np.ndarray:
        col = np.broadcast_to(np.array([184.0, 190.0, 198.0], dtype=np.float32), (len(pts), 3)).copy()
        board = (np.abs(pts[:, 0]) < 0.85) & (pts[:, 1] > -0.85) & (pts[:, 1] < -0.05)
        inner = (np.abs(pts[:, 0]) < 0.78) & (pts[:, 1] > -0.78) & (pts[:, 1] < -0.12)
        col[board] = np.array([72.0, 78.0, 86.0], dtype=np.float32)
        col[inner] = np.array([228.0, 232.0, 236.0], dtype=np.float32)
        return col

    _update_hit(t_bw, v_bw, (0.0, 0.0, -1.0), _back_wall_color)

    boxes = [
        ((-0.95, -0.15, 0.15, 0.90, 2.25, 2.85), (186.0, 134.0, 78.0)),
        ((0.35, 1.35, -0.05, 0.90, 3.35, 4.00), (68.0, 128.0, 168.0)),
    ]

    for bounds, base_rgb in boxes:
        x0, x1, y0, y1, z0, z1 = bounds
        b_col = np.array(base_rgb, dtype=np.float32)

        def _box_tex(pts: np.ndarray, _bounds=bounds, _b_col=b_col) -> np.ndarray:
            bx0, bx1, by0, by1, bz0, bz1 = _bounds
            stripe = 0.06 * np.sin((pts[:, 0] + pts[:, 1] + pts[:, 2]) * 26.0)
            ex = np.minimum(np.abs(pts[:, 0] - bx0), np.abs(pts[:, 0] - bx1))
            ey = np.minimum(np.abs(pts[:, 1] - by0), np.abs(pts[:, 1] - by1))
            ez = np.minimum(np.abs(pts[:, 2] - bz0), np.abs(pts[:, 2] - bz1))
            edge_dist = np.minimum(np.minimum(np.maximum(ex, ey), np.maximum(ey, ez)), np.maximum(ex, ez))
            trim = (edge_dist < 0.025).astype(np.float32)
            return _b_col[None, :] * (1.0 + stripe[:, None]) * (1.0 - 0.32 * trim[:, None])

        tz = z0 / np.maximum(rd[..., 2], 1e-6)
        pz = rd * tz[..., None]
        _update_hit(tz, (pz[..., 0] >= x0) & (pz[..., 0] <= x1) & (pz[..., 1] >= y0) & (pz[..., 1] <= y1), (0.0, 0.0, -1.0), _box_tex)

        with np.errstate(divide="ignore"):
            ty = y0 / np.where(np.abs(rd[..., 1]) > 1e-6, rd[..., 1], -1.0)
        py = rd * ty[..., None]
        _update_hit(ty, (rd[..., 1] > 0) & (py[..., 0] >= x0) & (py[..., 0] <= x1) & (py[..., 2] >= z0) & (py[..., 2] <= z1), (0.0, -1.0, 0.0), _box_tex)

        if x1 < 0:
            with np.errstate(divide="ignore"):
                tx = x1 / np.where(np.abs(rd[..., 0]) > 1e-6, rd[..., 0], 1.0)
            px = rd * tx[..., None]
            _update_hit(tx, (rd[..., 0] < 0) & (px[..., 1] >= y0) & (px[..., 1] <= y1) & (px[..., 2] >= z0) & (px[..., 2] <= z1), (1.0, 0.0, 0.0), _box_tex)
        elif x0 > 0:
            with np.errstate(divide="ignore"):
                tx = x0 / np.where(np.abs(rd[..., 0]) > 1e-6, rd[..., 0], -1.0)
            px = rd * tx[..., None]
            _update_hit(tx, (rd[..., 0] > 0) & (px[..., 1] >= y0) & (px[..., 1] <= y1) & (px[..., 2] >= z0) & (px[..., 2] <= z1), (-1.0, 0.0, 0.0), _box_tex)

    hit_pts = rd * best_t[..., None]
    light_pos = np.array([0.0, -1.30, 2.10], dtype=np.float32)
    l_vec = light_pos[None, None, :] - hit_pts
    l_dist = np.linalg.norm(l_vec, axis=-1, keepdims=True)
    l_dir = l_vec / np.maximum(l_dist, 1e-4)
    ndotl = np.clip(np.sum(normals * l_dir, axis=-1), 0.0, 1.0)

    # Soft contact shadows on the Y = 0.90m floor around each resting box footprint
    floor_mask = np.abs(hit_pts[..., 1] - 0.90) < 0.015
    contact_shadow = np.ones((height, width), dtype=np.float32)
    for (x0, x1, _y0, _y1, z0, z1), _ in boxes:
        dx_box = np.maximum(0.0, np.maximum(x0 - hit_pts[..., 0], hit_pts[..., 0] - x1))
        dz_box = np.maximum(0.0, np.maximum(z0 - hit_pts[..., 2], hit_pts[..., 2] - z1))
        dist_footprint = np.hypot(dx_box, dz_box)
        contact_shadow = np.minimum(contact_shadow, 0.55 + 0.45 * np.clip(dist_footprint / 0.22, 0.0, 1.0))
    contact_shadow = np.where(floor_mask, contact_shadow, 1.0)

    d_floor = np.abs(0.90 - hit_pts[..., 1])
    d_walls = np.minimum(1.90 - np.abs(hit_pts[..., 0]), 4.80 - hit_pts[..., 2])
    ao = 0.76 + 0.24 * np.clip(np.minimum(d_floor, d_walls) / 0.40, 0.0, 1.0)

    atten = 1.0 / (1.0 + 0.045 * (l_dist[..., 0] ** 2))
    shade = contact_shadow * ao * (0.38 + 0.82 * ndotl * atten)
    rgb = np.clip(albedo * shade[..., None], 0.0, 255.0).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()
