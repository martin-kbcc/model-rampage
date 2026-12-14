from __future__ import annotations

from fractions import Fraction
import io
import math

import av
import numpy as np
from PIL import Image, ImageDraw

_MP4_CACHE: dict[int, bytes] = {}


def _render_fruit_sprite(kind: str, radius: int = 27, seed: int = 1) -> Image.Image:
    """Renders a realistic 3D-lit shaded orange or green apple RGBA sprite recognized cleanly by Grounding DINO + SAM 2.1."""
    rng = np.random.default_rng(seed)
    pad = 10
    dim = radius * 2 + pad * 2
    yy, xx = np.mgrid[0:dim, 0:dim].astype(np.float32)
    cx = cy = dim * 0.5
    dx = (xx - cx) / float(radius)
    dy = (yy - cy) / float(radius)
    dist2 = dx * dx + dy * dy
    inside = dist2 <= 1.0

    # Lambertian 3D sphere normal + top-left directional illumination
    nz = np.sqrt(np.clip(1.0 - dist2, 0.0, 1.0))
    lx, ly, lz = -0.38, -0.42, 0.82
    diffuse = np.clip(dx * lx + dy * ly + nz * lz, 0.08, 1.0)
    spec = np.power(np.clip(dx * (-0.30) + dy * (-0.35) + nz * 0.89, 0.0, 1.0), 22.0)

    rgba = np.zeros((dim, dim, 4), dtype=np.uint8)

    # Soft contact shadow offset slightly down-right
    sdx = (xx - (cx + 4.0)) / (radius * 1.04)
    sdy = (yy - (cy + 5.0)) / (radius * 1.04)
    s_mask = (sdx * sdx + sdy * sdy <= 1.0) & (~inside)
    rgba[s_mask] = [8, 10, 14, 115]

    if kind == "orange":
        pores = rng.normal(0.0, 9.0, size=(dim, dim)).astype(np.float32)
        r_ch = np.clip(65.0 + 188.0 * diffuse + 70.0 * spec + pores, 0, 255)
        g_ch = np.clip(24.0 + 118.0 * diffuse + 58.0 * spec + 0.6 * pores, 0, 255)
        b_ch = np.clip(4.0 + 16.0 * diffuse + 45.0 * spec, 0, 255)
    else:
        # Crisp Granny-Smith green apple shading
        mottle = rng.normal(0.0, 5.0, size=(dim, dim)).astype(np.float32)
        r_ch = np.clip(22.0 + 88.0 * diffuse + 105.0 * spec + 0.5 * mottle, 0, 255)
        g_ch = np.clip(55.0 + 172.0 * diffuse + 95.0 * spec + mottle, 0, 255)
        b_ch = np.clip(14.0 + 48.0 * diffuse + 85.0 * spec, 0, 255)

    rgba[inside, 0] = r_ch[inside].astype(np.uint8)
    rgba[inside, 1] = g_ch[inside].astype(np.uint8)
    rgba[inside, 2] = b_ch[inside].astype(np.uint8)
    rgba[inside, 3] = 255

    img = Image.fromarray(rgba, mode="RGBA")
    draw = ImageDraw.Draw(img)
    if kind == "orange":
        # Small green citrus calyx star at top-right
        gx, gy = int(cx + radius * 0.15), int(cy - radius * 0.52)
        draw.ellipse((gx - 3, gy - 3, gx + 3, gy + 3), fill=(46, 110, 38, 255))
    else:
        # Apple top indentation, brown woody stem & small leaf
        sx, sy = int(cx), int(cy - radius * 0.72)
        draw.arc((sx - 6, sy - 2, sx + 6, sy + 6), start=15, end=165, fill=(38, 88, 24, 255), width=2)
        draw.line((sx, sy + 2, sx + 3, sy - 9), fill=(92, 58, 28, 255), width=3)
        draw.polygon(
            [(sx + 2, sy - 5), (sx + 13, sy - 10), (sx + 10, sy - 2)],
            fill=(54, 148, 42, 255),
        )
    return img


def encode_rgb_frames_to_mp4(frames_rgb: list[np.ndarray], fps: int = 12) -> bytes:
    """Encodes a list of `(H, W, 3)` uint8 RGB frames into a browser-compatible H.264 `yuv420p` `.mp4`."""
    if not frames_rgb:
        raise ValueError("Cannot encode empty frame list.")
    h, w, _ = frames_rgb[0].shape
    # Ensure even dimensions for yuv420p
    w_even = w - (w % 2)
    h_even = h - (h % 2)

    buf = io.BytesIO()
    container = av.open(buf, mode="w", format="mp4")
    codec_chosen = "libx264"
    stream = None
    for codec_name in ("libx264", "libopenh264", "mpeg4"):
        try:
            stream = container.add_stream(codec_name, rate=fps)
            codec_chosen = codec_name
            break
        except Exception:
            continue
    if stream is None:
        raise RuntimeError("No MP4 video encoder (libx264/mpeg4) available in PyAV.")

    stream.width = w_even
    stream.height = h_even
    stream.pix_fmt = "yuv420p"
    stream.time_base = Fraction(1, fps)
    if codec_chosen == "libx264":
        stream.options = {"crf": "21", "preset": "veryfast"}

    for idx, rgb in enumerate(frames_rgb):
        cropped = np.ascontiguousarray(rgb[:h_even, :w_even, :3], dtype=np.uint8)
        vf = av.VideoFrame.from_ndarray(cropped, format="rgb24")
        vf.pts = idx
        for packet in stream.encode(vf):
            container.mux(packet)

    for packet in stream.encode():
        container.mux(packet)
    container.close()
    return buf.getvalue()


def build_conveyor_tracking_mp4(*, num_frames: int = 36, fps: int = 12, seed: int = 42) -> bytes:
    """
    Generates a 3.0-second (36 frames @ 12 FPS, 480x360) sorting conveyor `.mp4` clip:
      - 3 Oranges moving smoothly left -> right across the virtual counting gate (`x = 0.50 = 240 px`)
      - 1 Green Apple moving smoothly left -> right across the virtual counting gate (`x = 0.50 = 240 px`)
      - 1 Jammed / Stalled Green Apple stuck against a guide rail inside the central inspection dwell zone
        (`[0.32..0.68]` -> `x ≈ 196 px`, left of `x = 240 px`) for the entire 3.0s duration!
    Ground truth:
      - Unique objects = 5 (3 oranges, 2 green apples)
      - Gate line crossings (`x = 0.50`) = 4 (`left_to_right`)
      - High-dwell / stalled objects (`zone_dwell_s >= 2.2s`) = 1
    """
    cache_key = (num_frames, fps, seed)
    if cache_key in _MP4_CACHE:
        return _MP4_CACHE[cache_key]

    w, h = 480, 360
    rng = np.random.default_rng(seed)

    sprites = {
        "orange_1": _render_fruit_sprite("orange", radius=26, seed=seed + 1),
        "orange_2": _render_fruit_sprite("orange", radius=27, seed=seed + 2),
        "orange_3": _render_fruit_sprite("orange", radius=25, seed=seed + 3),
        "apple_move": _render_fruit_sprite("green_apple", radius=26, seed=seed + 4),
        "apple_jam": _render_fruit_sprite("green_apple", radius=27, seed=seed + 5),
    }

    # Static conveyor texture tile scrolled horizontally each frame
    belt_noise = rng.integers(36, 48, size=(h, w * 2, 3), dtype=np.uint8)
    belt_noise[:, :, 2] = np.clip(belt_noise[:, :, 2].astype(np.int16) + 6, 0, 255).astype(np.uint8)

    frames: list[np.ndarray] = []
    for f_idx in range(num_frames):
        alpha = f_idx / float(max(1, num_frames - 1))  # 0.0 -> 1.0
        shift = (f_idx * 11) % w
        bg_arr = belt_noise[:, shift : shift + w, :].copy()
        # Subtle metallic side rails top & bottom
        bg_arr[0:22, :] = [64, 70, 82]
        bg_arr[h - 22 : h, :] = [64, 70, 82]
        # Subtle conveyor slats
        for slat_x in range((f_idx * 11) % 80, w, 80):
            bg_arr[22 : h - 22, max(0, slat_x - 1) : min(w, slat_x + 1)] = [52, 56, 66]

        canvas = Image.fromarray(bg_arr, mode="RGB").convert("RGBA")

        # 4 moving trajectories (all travel ~390 px across x=240 gate, spending ~1.3s inside [0.32..0.68])
        trajectories = [
            ("orange_1", 42.0 + 392.0 * alpha, 76.0 + 3.0 * math.sin(f_idx * 0.3)),
            ("apple_move", 58.0 + 384.0 * alpha, 152.0 + 2.5 * math.cos(f_idx * 0.25)),
            ("orange_2", 34.0 + 396.0 * alpha, 232.0 + 3.0 * math.sin(f_idx * 0.2 + 1.0)),
            ("orange_3", 68.0 + 376.0 * alpha, 298.0 + 2.0 * math.cos(f_idx * 0.3)),
            # 1 stalled green apple vibrating slightly at x=196 (inside dwell zone [154..326], left of gate x=240)
            ("apple_jam", 196.0 + 2.2 * math.sin(f_idx * 1.3), 192.0 + 1.8 * math.cos(f_idx * 1.1)),
        ]

        for sp_key, cx, cy in trajectories:
            sp = sprites[sp_key]
            px = int(round(cx - sp.width * 0.5))
            py = int(round(cy - sp.height * 0.5))
            canvas.alpha_composite(sp, dest=(px, py))

        frames.append(np.asarray(canvas.convert("RGB"), dtype=np.uint8))

    mp4_bytes = encode_rgb_frames_to_mp4(frames, fps=fps)
    _MP4_CACHE[cache_key] = mp4_bytes
    return mp4_bytes
