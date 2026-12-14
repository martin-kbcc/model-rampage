from __future__ import annotations

import io
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def build_brushed_metal_plate_png(*, inject_defect: bool = True, size: int = 512, seed: int = 42) -> bytes:
    """Generates a photorealistic brushed-aluminum inspection frame (wrap-padded so border stats match center)."""
    rng = np.random.default_rng(seed)
    pad = 64
    H, W = size + 2 * pad, size + 2 * pad

    coarse_noise = rng.normal(0.0, 1.0, (H, W)).astype(np.float32)
    fine_noise = rng.normal(0.0, 1.0, (H, W)).astype(np.float32)

    # Horizontal anisotropic machined brush streaks (cropped from padded buffer -> zero border artifacts)
    streaks_long = cv2.GaussianBlur(coarse_noise, (65, 3), sigmaX=18.0, sigmaY=0.6)[pad : pad + size, pad : pad + size]
    streaks_fine = cv2.GaussianBlur(fine_noise, (15, 1), sigmaX=4.0, sigmaY=0.1)[pad : pad + size, pad : pad + size]

    streaks_long = (streaks_long - streaks_long.mean()) / max(float(streaks_long.std()), 1e-5)
    streaks_fine = (streaks_fine - streaks_fine.mean()) / max(float(streaks_fine.std()), 1e-5)

    lum = 172.0 + 13.0 * streaks_long + 5.5 * streaks_fine
    rgb = np.stack(
        [
            np.clip(lum - 3.0, 0, 255),
            np.clip(lum, 0, 255),
            np.clip(lum + 5.0, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)

    img = Image.fromarray(rgb, mode="RGB")

    if inject_defect:
        # Realistic dark fracture pit, thermal oxidation scorch & jagged micro-cracks at (368, 176)
        overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        dcx, dcy = 368, 176
        od.ellipse([dcx - 34, dcy - 26, dcx + 36, dcy + 28], fill=(92, 46, 18, 165))
        od.ellipse([dcx - 20, dcy - 15, dcx + 22, dcy + 16], fill=(20, 16, 15, 240))
        od.polygon(
            [
                (dcx - 44, dcy + 18),
                (dcx - 12, dcy + 3),
                (dcx + 6, dcy - 8),
                (dcx + 46, dcy - 26),
                (dcx + 12, dcy - 2),
                (dcx - 10, dcy + 9),
            ],
            fill=(14, 12, 12, 248),
        )
        od.line([(dcx - 46, dcy + 19), (dcx - 11, dcy + 4), (dcx + 47, dcy - 25)], fill=(12, 10, 10, 255), width=4)
        od.line([(dcx - 26, dcy - 24), (dcx + 2, dcy - 1), (dcx + 31, dcy + 26)], fill=(28, 18, 14, 235), width=3)
        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=0.9))
        img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_industrial_pcb_png(*, inject_defect: bool = True, size: int = 512, seed: int = 42) -> bytes:
    """Generates a 512x512 asymmetric multi-component PCB (with JTAG header & barcode sticker) for few-shot WinCLIP+."""
    rng = np.random.default_rng(seed)
    base = np.zeros((size, size, 3), dtype=np.uint8)
    base[:, :] = (13, 62, 34)

    yy, xx = np.mgrid[0:size, 0:size]
    weave = (4.0 * np.sin(xx * (2 * np.pi / 16.0)) + 4.0 * np.sin(yy * (2 * np.pi / 16.0))).astype(np.int16)
    noise = rng.integers(-4, 5, size=(size, size, 3), dtype=np.int16)
    arr = np.clip(base.astype(np.int16) + weave[:, :, None] + noise, 0, 255).astype(np.uint8)

    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    trace_color = (46, 148, 86)
    via_ring = (212, 178, 76)
    for y in range(48, size - 48, 32):
        draw.line([(28, y), (size - 28, y)], fill=trace_color, width=2)
    for x in range(48, size - 48, 32):
        draw.line([(x, 28), (x, size - 48)], fill=trace_color, width=2)
    for y in range(64, size - 64, 64):
        for x in range(64, size - 64, 64):
            draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=via_ring, outline=(25, 85, 45))

    for x in range(40, size - 40, 20):
        draw.rectangle([x, 10, x + 11, 30], fill=(218, 176, 58), outline=(140, 108, 28))

    # Asymmetric normal features: left-edge JTAG pin block + bottom-left white QC barcode sticker
    draw.rectangle([14, 196, 36, 304], fill=(28, 32, 38), outline=(90, 98, 110), width=2)
    for py in range(208, 298, 16):
        draw.rectangle([20, py - 3, 30, py + 3], fill=(224, 190, 74))

    draw.rectangle([54, 424, 158, 466], fill=(238, 242, 245), outline=(180, 188, 196), width=1)
    for bx in range(62, 150, 5):
        bar_w = 2 if ((bx // 5) % 3 != 0) else 3
        draw.rectangle([bx, 431, bx + bar_w, 458], fill=(24, 28, 32))

    for cx, cy in [(26, 26), (size - 26, 26), (26, size - 26), (size - 26, size - 26)]:
        draw.ellipse([cx - 11, cy - 11, cx + 11, cy + 11], fill=(195, 165, 70))
        draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=(18, 24, 28))

    half = 34
    for cy in [176, 336]:
        for cx in [128, 256, 368]:
            for offset in range(-26, 28, 8):
                draw.rectangle([cx + offset - 2, cy - half - 7, cx + offset + 2, cy - half], fill=(205, 214, 222))
                draw.rectangle([cx + offset - 2, cy + half, cx + offset + 2, cy + half + 7], fill=(205, 214, 222))
                draw.rectangle([cx - half - 7, cy + offset - 2, cx - half, cy + offset + 2], fill=(205, 214, 222))
                draw.rectangle([cx + half, cy + offset - 2, cx + half + 7, cy + offset + 2], fill=(205, 214, 222))
            draw.rectangle([cx - half, cy - half, cx + half, cy + half], fill=(34, 38, 44), outline=(68, 74, 84), width=2)
            draw.ellipse([cx - half + 7, cy - half + 7, cx - half + 15, cy - half + 15], fill=(120, 128, 138))

    if inject_defect:
        overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        dcx, dcy = 368, 176
        od.ellipse([dcx - 38, dcy - 34, dcx + 40, dcy + 36], fill=(185, 78, 18, 185))
        od.ellipse([dcx - 25, dcy - 22, dcx + 26, dcy + 24], fill=(22, 12, 9, 240))
        od.ellipse([dcx - 12, dcy - 9, dcx + 14, dcy + 11], fill=(242, 138, 36, 225))
        od.line([(dcx - 44, dcy + 32), (dcx + 46, dcy - 36)], fill=(248, 214, 145, 245), width=4)
        od.line([(dcx - 32, dcy - 29), (dcx + 36, dcy + 31)], fill=(235, 95, 30, 225), width=3)
        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=1.1))
        img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
