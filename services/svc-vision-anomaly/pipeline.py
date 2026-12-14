from __future__ import annotations

import io
from pathlib import Path
import time
from typing import Any

import anomalib
from anomalib.models import WinClip
from anomalib.models.image.winclip.torch_model import WinClipModel
import cv2
import numpy as np
from PIL import Image
import polars as pl
import torch
import torch.nn.functional as F

from rampage_contracts import (
    ArtifactStore,
    DefectRegion,
    PredictRequest,
    PredictResponse,
    ValidateRequest,
    ValidateResponse,
    ValidationIssue,
    VisionAnomalySummary,
)

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
GRID_RESOLUTION = 64

_ENGINE_CACHE: dict[tuple[str, tuple[int, ...]], dict[str, Any]] = {}


def _ext_from_uri(uri: str) -> str:
    return Path(uri.split("?", 1)[0]).suffix.lower()


def _load_winclip_engine(device: str, scales: tuple[int, ...] = (2, 3)) -> dict[str, Any]:
    key = (device, scales)
    if key in _ENGINE_CACHE:
        return _ENGINE_CACHE[key]

    pre_processor = WinClip.configure_pre_processor()
    transform = getattr(pre_processor, "transform", pre_processor)

    wc_model = WinClipModel(scales=scales, apply_transform=False)
    if hasattr(wc_model, "tokenizer") and callable(wc_model.tokenizer):
        raw_tok = wc_model.tokenizer
        wc_model.tokenizer = lambda texts: raw_tok(texts).to(next(wc_model.clip.parameters()).device)

    wc_model.to(device)
    wc_model.eval()

    init_ref = getattr(wc_model, "reference_images", None)
    if isinstance(init_ref, torch.Tensor):
        init_ref = init_ref.detach().clone()
    init_buffers = {
        name: (buf.detach().clone() if isinstance(buf, torch.Tensor) else None)
        for name, buf in wc_model._buffers.items()
    }

    engine: dict[str, Any] = {
        "model": wc_model,
        "transform": transform,
        "init_reference_images": init_ref,
        "init_buffers": init_buffers,
        "active_setup_key": None,
        "anomalib_version": getattr(anomalib, "__version__", "2.x"),
        "device": device,
        "scales": scales,
    }
    _ENGINE_CACHE[key] = engine
    return engine


def _pil_list_to_preprocessed_batch(
    images: list[Image.Image],
    transform: Any,
    device: str,
) -> torch.Tensor:
    """Applies Anomalib's official WinClip PreProcessor (240x240 Bicubic + CLIP normalization)."""
    tensors: list[torch.Tensor] = []
    for img in images:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        chw = torch.from_numpy(np.transpose(arr, (2, 0, 1)))
        tensors.append(chw)
    batch = torch.stack(tensors, dim=0).to(device=device, dtype=torch.float32)
    return transform(batch)


def _run_pure_anomalib_winclip(
    pil_img: Image.Image,
    object_name: str,
    reference_pils: list[Image.Image],
    ref_cache_token: tuple[str, ...],
    scales: tuple[int, ...],
    device: str,
) -> tuple[float, np.ndarray, np.ndarray, int, str]:
    """Executes 100% pure Anomalib WinClipModel without any score or spatial heuristics."""
    engine = _load_winclip_engine(device=device, scales=scales)
    wc: WinClipModel = engine["model"]
    transform = engine["transform"]
    w_img, h_img = pil_img.size

    setup_key = (object_name, ref_cache_token)
    if engine["active_setup_key"] != setup_key:
        ref_batch = (
            _pil_list_to_preprocessed_batch(reference_pils, transform=transform, device=device)
            if reference_pils
            else None
        )
        # Clear cached reference_images & visual memory buffers when returning to 0-shot mode
        if ref_batch is None:
            if hasattr(wc, "reference_images"):
                init_ref = engine["init_reference_images"]
                wc.reference_images = init_ref.clone().to(device) if isinstance(init_ref, torch.Tensor) else init_ref
            for b_name, b_val in engine["init_buffers"].items():
                if b_name in wc._buffers:
                    wc._buffers[b_name] = b_val.clone().to(device) if isinstance(b_val, torch.Tensor) else None
            wc.k_shot = 0
        try:
            wc.setup(class_name=object_name, reference_images=ref_batch)
        except RuntimeError:
            # Anomalib setup hook fallback when internal tokenizer allocates on CPU
            wc.to("cpu")
            ref_cpu = ref_batch.cpu() if ref_batch is not None else None
            wc.setup(class_name=object_name, reference_images=ref_cpu)
        wc.to(device)
        wc.eval()
        engine["active_setup_key"] = setup_key

    input_batch = _pil_list_to_preprocessed_batch([pil_img], transform=transform, device=device)

    with torch.no_grad():
        out = wc(input_batch)

    if hasattr(out, "pred_score") and hasattr(out, "anomaly_map"):
        pred_score_t = out.pred_score
        amap_t = out.anomaly_map
    elif isinstance(out, tuple) and len(out) >= 2:
        pred_score_t, amap_t = out[0], out[1]
    elif isinstance(out, dict) and "anomaly_map" in out:
        pred_score_t = out["pred_score"]
        amap_t = out["anomaly_map"]
    else:
        raise RuntimeError(f"Unexpected WinClipModel output type: {type(out)}")

    if amap_t.ndim == 3:
        amap_t = amap_t.unsqueeze(1)

    # Pure bilinear resize from WinCLIP's 240x240 output tensor to image coordinates and 64x64 UI grid
    amap_full = (
        F.interpolate(amap_t.float(), size=(h_img, w_img), mode="bilinear", align_corners=False)
        .squeeze()
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )
    amap_grid = (
        F.interpolate(amap_t.float(), size=(GRID_RESOLUTION, GRID_RESOLUTION), mode="bilinear", align_corners=False)
        .squeeze()
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    raw_pred_score = float(pred_score_t.reshape(-1)[0].item())
    k_shot = int(getattr(wc, "k_shot", 0))
    mode_tag = f"{k_shot}-Shot WinCLIP+" if k_shot > 0 else "0-Shot WinCLIP"
    model_label = f"Anomalib {engine['anomalib_version']} {mode_tag} (ViT-B/16+240)"
    return raw_pred_score, amap_full, amap_grid, k_shot, model_label


def _extract_level_set_regions(
    anomaly_map: np.ndarray,
    threshold: float,
) -> tuple[list[DefectRegion], float]:
    """Pure threshold level-set connected components over raw WinClipModel anomaly_map."""
    h, w = anomaly_map.shape
    total_px = float(max(1, h * w))
    mask = (anomaly_map >= threshold).astype(np.uint8)
    defect_coverage_pct = round(float(mask.sum() / total_px) * 100.0, 3)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(16, int(0.0005 * total_px))
    raw_regions: list[tuple[float, DefectRegion]] = []

    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        comp_vals = anomaly_map[labels == lbl]
        peak = round(float(comp_vals.max()), 4)
        mean_v = round(float(comp_vals.mean()), 4)
        area_pct = round((area / total_px) * 100.0, 3)
        cx, cy = int(round(centroids[lbl][0])), int(round(centroids[lbl][1]))
        raw_regions.append(
            (
                peak,
                DefectRegion(
                    region_id=0,
                    bbox=[x, y, bw, bh],
                    peak_score=peak,
                    mean_score=mean_v,
                    area_pct=area_pct,
                    centroid=[cx, cy],
                ),
            )
        )

    raw_regions.sort(key=lambda item: item[0], reverse=True)
    ranked: list[DefectRegion] = []
    for idx, (_, reg) in enumerate(raw_regions[:12], start=1):
        reg.region_id = idx
        ranked.append(reg)
    return ranked, defect_coverage_pct


def _render_heatmap_artifacts(
    orig_rgb: np.ndarray,
    anomaly_map: np.ndarray,
    threshold: float,
    regions: list[DefectRegion],
) -> tuple[bytes, bytes, bytes]:
    """Renders PNG visual layers strictly from the raw anomaly_map and active threshold."""
    map_min = float(anomaly_map.min())
    map_max = float(anomaly_map.max())
    span = max(map_max - map_min, 1e-5)

    # Full thermal field stretched strictly across [map_min, map_max] for visual inspection
    norm_field = np.clip((anomaly_map - map_min) / span, 0.0, 1.0)
    turbo_bgr = cv2.applyColorMap((norm_field * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    turbo_rgb = cv2.cvtColor(turbo_bgr, cv2.COLOR_BGR2RGB)

    # Threshold-driven RGBA hotspot layer: 0 alpha below threshold, smooth ramp above threshold
    above_span = max(map_max - threshold, 1e-4)
    alpha = np.where(
        anomaly_map >= threshold,
        np.clip(0.35 + 0.65 * ((anomaly_map - threshold) / above_span), 0.0, 1.0),
        0.0,
    )
    alpha_u8 = (alpha * 240.0).astype(np.uint8)
    rgba = np.dstack([turbo_rgb, alpha_u8])
    buf_rgba = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf_rgba, format="PNG")

    buf_full = io.BytesIO()
    Image.fromarray(turbo_rgb, mode="RGB").save(buf_full, format="PNG")

    a_f = (alpha_u8.astype(np.float32) / 255.0)[:, :, None] * 0.72
    blended = np.clip(
        orig_rgb.astype(np.float32) * (1.0 - a_f) + turbo_rgb.astype(np.float32) * a_f,
        0,
        255,
    ).astype(np.uint8)
    bgr_annot = cv2.cvtColor(blended, cv2.COLOR_RGB2BGR)
    for reg in regions:
        x, y, bw, bh = reg.bbox
        cv2.rectangle(bgr_annot, (x, y), (x + bw, y + bh), (75, 55, 245), 2)
        label = f"#{reg.region_id} {reg.peak_score:.3f}"
        cv2.putText(
            bgr_annot,
            label,
            (x, max(16, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    buf_overlay = io.BytesIO()
    Image.fromarray(cv2.cvtColor(bgr_annot, cv2.COLOR_BGR2RGB), mode="RGB").save(buf_overlay, format="PNG")
    return buf_rgba.getvalue(), buf_full.getvalue(), buf_overlay.getvalue()


def validate_vision_input(store: ArtifactStore, req: ValidateRequest) -> ValidateResponse:
    ext = _ext_from_uri(req.input_uri)
    if ext not in SUPPORTED_EXTENSIONS:
        return ValidateResponse(
            valid=False,
            issues=[
                ValidationIssue(
                    severity="error",
                    code="UNSUPPORTED_IMAGE_FORMAT",
                    message=f"Extension '{ext}' is not supported. Expected one of {sorted(SUPPORTED_EXTENSIONS)}.",
                )
            ],
        )

    try:
        raw = store.download_bytes(req.input_uri)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        return ValidateResponse(
            valid=False,
            issues=[ValidationIssue(severity="error", code="IMAGE_DECODE_ERROR", message=str(exc))],
        )

    w, h = img.size
    if w < 32 or h < 32:
        return ValidateResponse(
            valid=False,
            issues=[
                ValidationIssue(
                    severity="error",
                    code="IMAGE_TOO_SMALL",
                    message=f"Image dimensions ({w}x{h}) must be at least 32x32 pixels.",
                )
            ],
        )

    return ValidateResponse(
        valid=True,
        inferred_schema={"width": str(w), "height": str(h), "channels": "3 (RGB)", "extension": ext},
        row_count=1,
        issues=[],
    )


def run_vision_anomaly(store: ArtifactStore, req: PredictRequest) -> PredictResponse:
    t0 = time.perf_counter()
    warnings: list[str] = []
    try:
        ext = _ext_from_uri(req.input_uri)
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported image extension '{ext}'.")

        raw = store.download_bytes(req.input_uri)
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")

        max_side = 1024
        if max(pil_img.size) > max_side:
            scale = max_side / float(max(pil_img.size))
            new_sz = (int(round(pil_img.size[0] * scale)), int(round(pil_img.size[1] * scale)))
            pil_img = pil_img.resize(new_sz, resample=Image.Resampling.BICUBIC)
            warnings.append(f"Resized high-res frame to {new_sz[0]}x{new_sz[1]} prior to WinCLIP 240x240 transform.")

        w_img, h_img = pil_img.size
        object_name = str(req.parameters.get("object_name") or "object").strip()
        threshold = float(req.parameters.get("threshold") if req.parameters.get("threshold") is not None else 0.50)

        raw_scales = req.parameters.get("scales")
        scales = tuple(int(s) for s in raw_scales) if isinstance(raw_scales, (list, tuple)) and raw_scales else (2, 3)

        raw_refs = req.parameters.get("reference_uris") or []
        if isinstance(raw_refs, str):
            raw_refs = [raw_refs]
        reference_uris = [str(u).strip() for u in raw_refs if str(u).strip()]

        reference_pils: list[Image.Image] = []
        for r_uri in reference_uris:
            r_bytes = store.download_bytes(r_uri)
            reference_pils.append(Image.open(io.BytesIO(r_bytes)).convert("RGB"))

        device = "cpu" if req.hardware_bracket == "cpu" or not torch.cuda.is_available() else "cuda"

        raw_score, anomaly_map, anomaly_grid, k_shot, model_label = _run_pure_anomalib_winclip(
            pil_img=pil_img,
            object_name=object_name,
            reference_pils=reference_pils,
            ref_cache_token=tuple(reference_uris),
            scales=scales,
            device=device,
        )

        # 100% unmanipulated WinClipModel score & strict threshold comparison
        anomaly_score = round(raw_score, 4)
        map_min = round(float(anomaly_map.min()), 4)
        map_max = round(float(anomaly_map.max()), 4)
        map_p90 = round(float(np.percentile(anomaly_map, 90.0)), 4)
        is_anomalous = bool(anomaly_score >= threshold)

        regions, coverage_pct = _extract_level_set_regions(anomaly_map, threshold=threshold)

        if k_shot == 0:
            warnings.append(
                f"0-shot raw WinCLIP scores are uncalibrated (map range [{map_min:.3f}, {map_max:.3f}]). "
                "Use the Right-Pane Live Threshold Slider or supply 1-3 normal reference_uris for few-shot calibration."
            )

        orig_rgb = np.asarray(pil_img, dtype=np.uint8)
        rgba_png, full_png, overlay_png = _render_heatmap_artifacts(orig_rgb, anomaly_map, threshold, regions)

        src_buf = io.BytesIO()
        pil_img.save(src_buf, format="PNG")

        prefix = req.output_prefix.strip("/")
        src_uri = store.upload_bytes(src_buf.getvalue(), f"{prefix}/source.png", content_type="image/png")
        rgba_uri = store.upload_bytes(rgba_png, f"{prefix}/heatmap_rgba.png", content_type="image/png")
        full_uri = store.upload_bytes(full_png, f"{prefix}/heatmap_full.png", content_type="image/png")
        overlay_uri = store.upload_bytes(overlay_png, f"{prefix}/overlay.png", content_type="image/png")

        if regions:
            reg_df = pl.DataFrame(
                [
                    {
                        "region_id": r.region_id,
                        "x": r.bbox[0],
                        "y": r.bbox[1],
                        "width": r.bbox[2],
                        "height": r.bbox[3],
                        "centroid_x": r.centroid[0],
                        "centroid_y": r.centroid[1],
                        "area_pct": r.area_pct,
                        "peak_score": r.peak_score,
                        "mean_score": r.mean_score,
                    }
                    for r in regions
                ]
            )
        else:
            reg_df = pl.DataFrame(
                schema={
                    "region_id": pl.Int64,
                    "x": pl.Int64,
                    "y": pl.Int64,
                    "width": pl.Int64,
                    "height": pl.Int64,
                    "centroid_x": pl.Int64,
                    "centroid_y": pl.Int64,
                    "area_pct": pl.Float64,
                    "peak_score": pl.Float64,
                    "mean_score": pl.Float64,
                }
            )

        pq_buf = io.BytesIO()
        reg_df.write_parquet(pq_buf)
        pq_uri = store.upload_bytes(
            pq_buf.getvalue(),
            f"{prefix}/defect_regions.parquet",
            content_type="application/octet-stream",
        )

        counts, edges = np.histogram(anomaly_map.reshape(-1), bins=25, range=(0.0, 1.0))
        total_px = float(max(1, anomaly_map.size))
        histogram = [
            {
                "bin_start": round(float(edges[i]), 2),
                "bin_end": round(float(edges[i + 1]), 2),
                "pct_pixels": round(float(counts[i] / total_px) * 100.0, 3),
            }
            for i in range(len(counts))
        ]

        grid_nested = [[round(float(val), 4) for val in row] for row in anomaly_grid]

        canvas_uri = store.put_json(
            {
                "chart_type": "vision_anomaly",
                "model_used": model_label,
                "object_name": object_name,
                "k_shot": k_shot,
                "prompt_context": req.context_notes,
                "anomaly_score": anomaly_score,
                "map_min": map_min,
                "map_max": map_max,
                "map_p90": map_p90,
                "threshold": threshold,
                "is_anomalous": is_anomalous,
                "defect_coverage_pct": coverage_pct,
                "image_width": w_img,
                "image_height": h_img,
                "source_image_uri": src_uri,
                "heatmap_rgba_uri": rgba_uri,
                "heatmap_full_uri": full_uri,
                "overlay_png_uri": overlay_uri,
                "anomaly_grid": grid_nested,
                "score_histogram": histogram,
                "regions": [r.model_dump() for r in regions],
            },
            f"{prefix}/canvas.json",
        )

        summary = VisionAnomalySummary(
            model_used=model_label,
            object_name=object_name,
            k_shot=k_shot,
            anomaly_score=anomaly_score,
            map_min=map_min,
            map_max=map_max,
            threshold=threshold,
            is_anomalous=is_anomalous,
            defect_coverage_pct=coverage_pct,
            defect_regions_count=len(regions),
            regions=regions,
            source_image_uri=src_uri,
            heatmap_rgba_uri=rgba_uri,
            overlay_png_uri=overlay_uri,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=pq_uri,
            canvas_payload_uri=canvas_uri,
            execution_time_ms=elapsed_ms,
            summary=summary,
            warnings=warnings,
        )
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return PredictResponse(
            request_id=req.request_id,
            status="failed",
            execution_time_ms=elapsed_ms,
            error_message=f"{type(exc).__name__}: {exc}",
        )
