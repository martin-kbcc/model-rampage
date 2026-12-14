from __future__ import annotations

import io
import numpy as np
from PIL import Image


def _gaussian_blur_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Pure float32 separable 2D Gaussian blur (reflect-padded, zero OpenCV dependency)."""
    radius = max(1, int(round(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (x / max(sigma, 1e-4)) ** 2)
    kernel /= kernel.sum()

    pad_x = np.pad(arr, ((0, 0), (radius, radius)), mode="reflect")
    blur_x = sum(kernel[i] * pad_x[:, i : i + arr.shape[1]] for i in range(len(kernel)))

    pad_y = np.pad(blur_x, ((radius, radius), (0, 0)), mode="reflect")
    blur_xy = sum(kernel[i] * pad_y[i : i + arr.shape[0], :] for i in range(len(kernel)))
    return np.asarray(blur_xy, dtype=np.float32)


def build_dense_conveyor_count_png(
    *,
    orange_count: int = 22,
    green_apple_count: int = 8,
    size: int = 640,
    seed: int = 42,
) -> bytes:
    """Renders a 3D-shaded 30-object optical sorting conveyor (22 oranges + 8 green apples) for dense counting & area metrology."""
    rng = np.random.default_rng(seed)

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    rib = 3.5 * np.sin(yy * (2.0 * np.pi / 28.0))
    belt_noise = _gaussian_blur_2d(rng.normal(0.0, 2.2, (size, size)).astype(np.float32), 1.0)
    base_lum = 36.0 + rib + belt_noise
    canvas = np.stack([base_lum - 2.0, base_lum, base_lum + 3.0], axis=-1)
    canvas = np.clip(canvas, 18.0, 62.0)

    total_target = orange_count + green_apple_count
    specs: list[tuple[str, int]] = (
        [("orange", int(r)) for r in rng.integers(22, 31, size=orange_count)]
        + [("green apple", int(r)) for r in rng.integers(23, 31, size=green_apple_count)]
    )
    rng.shuffle(specs)

    placed: list[tuple[float, float, int, str]] = []
    margin = 38
    for cls_name, radius in specs:
        for _ in range(2500):
            cx = float(rng.uniform(margin, size - margin))
            cy = float(rng.uniform(margin, size - margin))
            if all(np.hypot(cx - px, cy - py) >= (radius + pr + 9.0) for px, py, pr, _ in placed):
                placed.append((cx, cy, radius, cls_name))
                break

    assert len(placed) == total_target, f"Placed {len(placed)}/{total_target} objects"

    shadow_layer = np.zeros((size, size), dtype=np.float32)
    for cx, cy, r, _ in placed:
        dx = (xx - (cx + 6.0)) / (r * 1.05)
        dy = (yy - (cy + 7.0)) / (r * 0.98)
        mask = (dx * dx + dy * dy) <= 1.0
        shadow_layer[mask] = np.maximum(
            shadow_layer[mask],
            0.48 * (1.0 - 0.5 * (dx[mask] ** 2 + dy[mask] ** 2)),
        )
    shadow_layer = _gaussian_blur_2d(shadow_layer, 4.2)
    canvas *= (1.0 - shadow_layer[:, :, None])

    pore_fine = _gaussian_blur_2d(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), 0.8)
    pore_med = _gaussian_blur_2d(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), 2.2)

    light_dir = np.array([-0.36, -0.42, 0.83], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)

    for cx, cy, r, cls_name in placed:
        x0, x1 = max(0, int(cx - r - 2)), min(size, int(cx + r + 3))
        y0, y1 = max(0, int(cy - r - 2)), min(size, int(cy + r + 3))

        lx = (xx[y0:y1, x0:x1] - cx) / float(r)
        ly = (yy[y0:y1, x0:x1] - cy) / float(r)
        r2 = lx * lx + ly * ly
        inside = r2 <= 1.0
        if not np.any(inside):
            continue

        lz = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
        ndotl = np.clip(lx * light_dir[0] + ly * light_dir[1] + lz * light_dir[2], 0.0, 1.0)
        diffuse = 0.34 + 0.72 * ndotl

        hz_vec = light_dir + np.array([0.0, 0.0, 1.0], dtype=np.float32)
        hz_vec /= np.linalg.norm(hz_vec)
        ndoth = np.clip(lx * hz_vec[0] + ly * hz_vec[1] + lz * hz_vec[2], 0.0, 1.0)

        p_f = pore_fine[y0:y1, x0:x1]
        p_m = pore_med[y0:y1, x0:x1]

        if cls_name == "orange":
            base_col = np.array([244.0, 124.0, 16.0], dtype=np.float32)
            tex = 1.0 + 0.055 * p_f + 0.03 * p_m
            spec = (ndoth ** 20) * 48.0
            rgb_patch = base_col[None, None, :] * (diffuse * tex)[:, :, None] + spec[:, :, None]
            calyx_d2 = (lx - 0.12) ** 2 + (ly + 0.10) ** 2
            rgb_patch[inside & (calyx_d2 < 0.022)] = np.array([88.0, 102.0, 34.0], dtype=np.float32)
        else:
            base_col = np.array([112.0, 196.0, 42.0], dtype=np.float32)
            tex = 1.0 + 0.025 * p_f + 0.045 * p_m
            spec = (ndoth ** 34) * 78.0
            rgb_patch = base_col[None, None, :] * (diffuse * tex)[:, :, None] + spec[:, :, None]
            hollow_d2 = (lx - 0.05) ** 2 + (ly + 0.18) ** 2
            rgb_patch[inside & (hollow_d2 < 0.055)] *= 0.62
            stem = inside & (np.abs(lx - 0.08 - 0.35 * (ly + 0.18)) < 0.045) & (ly < -0.14) & (ly > -0.44)
            rgb_patch[stem] = np.array([86.0, 56.0, 28.0], dtype=np.float32)

        alpha = np.clip((1.0 - np.sqrt(np.clip(r2, 0.0, 1.2))) * float(r), 0.0, 1.0)
        patch_bg = canvas[y0:y1, x0:x1]
        canvas[y0:y1, x0:x1] = (
            patch_bg * (1.0 - alpha[:, :, None]) + np.clip(rgb_patch, 0.0, 255.0) * alpha[:, :, None]
        )

    buf = io.BytesIO()
    Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB").save(buf, format="PNG")
    return buf.getvalue()
