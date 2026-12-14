from __future__ import annotations

import io
import math
import numpy as np
import tifffile


def _smooth_field(rng: np.random.Generator, h: int, w: int, sigma: float) -> np.ndarray:
    arr = rng.normal(0.0, 1.0, (h, w)).astype(np.float32)
    rad = max(1, int(round(2.5 * sigma)))
    x = np.arange(-rad, rad + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / max(sigma, 1e-4)) ** 2)
    k /= k.sum()
    px = np.pad(arr, ((0, 0), (rad, rad)), mode="reflect")
    bx = sum(k[i] * px[:, i : i + w] for i in range(len(k)))
    py = np.pad(bx, ((rad, rad), (0, 0)), mode="reflect")
    bxy = sum(k[i] * py[i : i + h, :] for i in range(len(k)))
    bxy = (bxy - bxy.mean()) / max(float(bxy.std()), 1e-5)
    return bxy.astype(np.float32)


def build_multitemporal_hls_burn_scar_tiff(
    *,
    size: int = 224,
    num_frames: int = 4,
    inject_disturbance: bool = True,
    seed: int = 42,
) -> bytes:
    """
    Generates a 16-bit uint16 Harmonized Landsat Sentinel-2 (HLS) 6-band x T-pass tensor (T, 6, H, W)
    in official surface reflectance units (0..10000) ordered [B02 Blue, B03 Green, B04 Red, B8A NIR, B11 SWIR1, B12 SWIR2]:
      - Forested mountain ridge (high NIR ~3650, low SWIR2 ~840)
      - Meandering river channel (water: low NIR ~230, low SWIR ~110)
      - Agricultural valley terrace (NIR ~2850, SWIR1 ~2250, SWIR2 ~1620)
      - On final pass t_{T-1}: optically subtle / smoke-veiled ~265 ha wildfire burn scar centered at (152, 76)
        where visible RGB stays dark, Narrow NIR collapses (3650 -> 880), and SWIR2 spikes (840 -> 3550).
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)

    terrain = _smooth_field(rng, size, size, sigma=18.0)
    canopy_tex = _smooth_field(rng, size, size, sigma=3.2)

    # Meandering river channel running diagonally across lower-left quadrant
    river_center_y = 0.68 * size + 18.0 * np.sin(2.0 * math.pi * xx / (0.85 * size))
    river_mask = np.abs(yy - river_center_y) <= 5.5

    # Upper-right forested ridge vs lower agricultural terrace
    ridge_line = 0.62 * size - 0.22 * xx + 10.0 * terrain
    forest_mask = (yy < ridge_line) & (~river_mask)
    agri_mask = (~forest_mask) & (~river_mask)

    # Base 6-band reflectance spectra (in HLS 0..10000 scale)
    forest_spec = np.array([410.0, 690.0, 460.0, 3680.0, 1540.0, 830.0], dtype=np.float32)
    agri_spec = np.array([760.0, 1140.0, 1260.0, 2860.0, 2280.0, 1640.0], dtype=np.float32)
    water_spec = np.array([590.0, 740.0, 490.0, 230.0, 135.0, 95.0], dtype=np.float32)

    cube = np.zeros((num_frames, 6, size, size), dtype=np.float32)

    for t_idx in range(num_frames):
        # Mild natural seasonal phenology across passes
        season = 1.0 + 0.025 * math.sin(2.0 * math.pi * t_idx / max(1, num_frames))
        sensor_noise = rng.normal(0.0, 22.0, (6, size, size)).astype(np.float32)

        for b_idx in range(6):
            band = np.zeros((size, size), dtype=np.float32)
            band[forest_mask] = forest_spec[b_idx] * season * (1.0 + 0.055 * canopy_tex[forest_mask])
            band[agri_mask] = agri_spec[b_idx] * (1.0 + 0.045 * terrain[agri_mask])
            band[river_mask] = water_spec[b_idx] * (1.0 + 0.02 * canopy_tex[river_mask])
            cube[t_idx, b_idx] = band + sensor_noise[b_idx]

    # Inject wildfire burn scar + light smoke veil ONLY on the latest satellite pass (t = num_frames - 1)
    if inject_disturbance:
        cx, cy = 152.0, 76.0
        ang = np.arctan2(yy - cy, xx - cx)
        lobe_r = 31.0 + 5.5 * np.sin(3.0 * ang + 0.6) + 3.5 * np.cos(5.0 * ang) + 2.5 * canopy_tex
        dist = np.hypot((xx - cx) * 0.92, (yy - cy) * 1.08)
        scar_weight = np.clip((lobe_r - dist) / 4.0, 0.0, 1.0) * forest_mask.astype(np.float32)

        # In visible RGB (B02..B04), dark ash + thin smoke haze barely shifts brightness (~500-720),
        # while Narrow NIR (B8A) collapses to ~860 and SWIR1/SWIR2 spike to ~2880 / ~3620!
        burn_spec = np.array([560.0, 650.0, 720.0, 860.0, 2880.0, 3620.0], dtype=np.float32)
        last_t = num_frames - 1
        for b_idx in range(6):
            target_b = burn_spec[b_idx] * (1.0 + 0.04 * canopy_tex)
            cube[last_t, b_idx] = (
                cube[last_t, b_idx] * (1.0 - scar_weight) + target_b * scar_weight
            )

    cube_u16 = np.clip(np.round(cube), 0, 10000).astype(np.uint16)
    buf = io.BytesIO()
    tifffile.imwrite(buf, cube_u16, photometric="minisblack")
    return buf.getvalue()
