from __future__ import annotations

import inspect
import io
from pathlib import Path
import re
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image
import polars as pl
import torch
from torchvision.ops import batched_nms
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    Sam2Model,
    Sam2Processor,
)

from rampage_contracts import (
    ArtifactStore,
    PredictRequest,
    PredictResponse,
    SegmentedInstanceSummary,
    ValidateRequest,
    ValidateResponse,
    ValidationIssue,
    VisionSegmentationSummary,
)

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
DINO_MODEL_ID = "IDEA-Research/grounding-dino-base"
SAM2_MODEL_ID = "facebook/sam2.1-hiera-small"

# Distinct high-contrast RGB palette for multi-class / multi-instance visualization
CLASS_PALETTE: list[tuple[int, int, int]] = [
    (249, 115, 22),   # vibrant orange
    (16, 185, 129),   # emerald
    (56, 189, 248),   # sky blue
    (244, 63, 94),    # rose
    (168, 85, 247),   # purple
    (234, 179, 8),    # yellow
    (20, 184, 166),   # teal
    (236, 72, 153),   # pink
]

_ENGINE_CACHE: dict[str, dict[str, Any]] = {}


def _ext_from_uri(uri: str) -> str:
    return Path(uri.split("?", 1)[0]).suffix.lower()


def _load_grounded_sam2_engine(device: str) -> dict[str, Any]:
    if device in _ENGINE_CACHE:
        return _ENGINE_CACHE[device]

    dino_processor = AutoProcessor.from_pretrained(DINO_MODEL_ID)
    dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(DINO_MODEL_ID).to(device)
    dino_model.eval()

    sam_processor = Sam2Processor.from_pretrained(SAM2_MODEL_ID)
    sam_model = Sam2Model.from_pretrained(SAM2_MODEL_ID).to(device)
    sam_model.eval()

    engine = {
        "dino_processor": dino_processor,
        "dino_model": dino_model,
        "sam_processor": sam_processor,
        "sam_model": sam_model,
        "device": device,
    }
    _ENGINE_CACHE[device] = engine
    return engine


def _parse_prompt_classes(raw_prompts: Any, context_notes: str | None) -> list[str]:
    items: list[str] = []
    if isinstance(raw_prompts, (list, tuple)):
        for p in raw_prompts:
            items.extend(re.split(r"[.,;\n]+", str(p)))
    elif isinstance(raw_prompts, str) and raw_prompts.strip():
        items.extend(re.split(r"[.,;\n]+", raw_prompts))
    elif context_notes and context_notes.strip():
        items.extend(re.split(r"[.,;\n]+", context_notes))

    cleaned: list[str] = []
    seen: set[str] = set()
    for item in items:
        s = re.sub(r"\s+", " ", item.strip().lower()).strip(".")
        if s and s not in seen:
            seen.add(s)
            cleaned.append(s)
    return cleaned or ["object"]


def _canonicalize_label(raw_label: Any, requested_classes: list[str]) -> str:
    text = re.sub(r"\s+", " ", str(raw_label or "").strip().lower()).strip(".")
    if not text:
        return "unlabeled"
    if text in requested_classes:
        return text
    text_tokens = set(text.split())
    # Only match a candidate whose full token set appears in DINO's predicted span (longest token set first)
    subset_matches = [
        cand for cand in requested_classes
        if set(cand.split()).issubset(text_tokens)
    ]
    if subset_matches:
        return max(subset_matches, key=lambda c: (len(c.split()), len(c)))
    # Otherwise pick highest token Jaccard overlap without forcing shorter span into longer superstring
    best_cand, best_jacc = text, 0.0
    for cand in requested_classes:
        c_tokens = set(cand.split())
        jacc = len(text_tokens & c_tokens) / float(len(text_tokens | c_tokens))
        if jacc > best_jacc:
            best_cand, best_jacc = cand, jacc
    return best_cand if best_jacc >= 0.5 else text


def _extract_svg_polygon(mask_u8: np.ndarray) -> list[list[float]]:
    """Extracts simplified outer contour vertices [[x, y], ...] from a binary SAM 2.1 mask for interactive SVG rendering."""
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    largest = max(contours, key=cv2.contourArea)
    perim = float(cv2.arcLength(largest, True))
    eps = max(1.2, 0.012 * perim)
    approx = cv2.approxPolyDP(largest, eps, True)
    pts = approx.reshape(-1, 2)
    return [[round(float(x), 1), round(float(y), 1)] for x, y in pts]


def _run_grounded_sam2_inference(
    pil_img: Image.Image,
    classes: list[str],
    box_threshold: float,
    text_threshold: float,
    nms_threshold: float,
    device: str,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    engine = _load_grounded_sam2_engine(device)
    dino_processor = engine["dino_processor"]
    dino_model = engine["dino_model"]
    sam_processor = engine["sam_processor"]
    sam_model = engine["sam_model"]

    w_img, h_img = pil_img.size
    dino_prompt_str = ". ".join(classes) + "."

    dino_inputs = dino_processor(images=pil_img, text=dino_prompt_str, return_tensors="pt").to(device)
    with torch.no_grad():
        dino_outputs = dino_model(**dino_inputs)

    post_fn = dino_processor.post_process_grounded_object_detection
    sig = inspect.signature(post_fn)
    post_kwargs: dict[str, Any] = {
        "outputs": dino_outputs,
        "target_sizes": [(h_img, w_img)],
    }
    if "input_ids" in sig.parameters:
        post_kwargs["input_ids"] = dino_inputs["input_ids"]
    if "threshold" in sig.parameters:
        post_kwargs["threshold"] = box_threshold
    elif "box_threshold" in sig.parameters:
        post_kwargs["box_threshold"] = box_threshold
    if "text_threshold" in sig.parameters:
        post_kwargs["text_threshold"] = text_threshold

    det = post_fn(**post_kwargs)[0]
    boxes_t: torch.Tensor = det["boxes"].detach().cpu().float()
    scores_t: torch.Tensor = det["scores"].detach().cpu().float()
    raw_labels = det.get("text_labels") if det.get("text_labels") is not None else det.get("labels", [])
    labels_list = [_canonicalize_label(lbl, classes) for lbl in raw_labels]

    if boxes_t.numel() == 0:
        return [], np.zeros((h_img, w_img), dtype=bool)

    # Clamp boxes to image bounds and apply standard NMS to deduplicate overlapping queries
    boxes_t[:, 0].clamp_(0, w_img - 1)
    boxes_t[:, 1].clamp_(0, h_img - 1)
    boxes_t[:, 2].clamp_(1, w_img)
    boxes_t[:, 3].clamp_(1, h_img)

    unique_labels = {lbl: idx for idx, lbl in enumerate(dict.fromkeys(labels_list))}
    label_ids_t = torch.tensor([unique_labels[lbl] for lbl in labels_list], dtype=torch.int64)
    keep_idx = batched_nms(boxes_t, scores_t, label_ids_t, nms_threshold).tolist()
    boxes_xyxy = [boxes_t[i].tolist() for i in keep_idx]
    kept_scores = [float(scores_t[i].item()) for i in keep_idx]
    kept_labels = [labels_list[i] for i in keep_idx]

    # Stage 2: Chunked SAM 2.1 Hiera-Small box-prompted segmentation (select highest predicted IoU mask per box)
    chunk_size = 16
    union_mask = np.zeros((h_img, w_img), dtype=bool)
    total_px = float(max(1, w_img * h_img))
    instances: list[dict[str, Any]] = []

    post_mask_sig = inspect.signature(sam_processor.post_process_masks)

    for start in range(0, len(boxes_xyxy), chunk_size):
        chunk_boxes = boxes_xyxy[start : start + chunk_size]
        sam_inputs = sam_processor(
            images=pil_img,
            input_boxes=[chunk_boxes],
            return_tensors="pt",
        )
        orig_sizes = sam_inputs["original_sizes"]
        if hasattr(orig_sizes, "cpu"):
            orig_sizes = orig_sizes.cpu()
        reshaped_sizes = sam_inputs.get("reshaped_input_sizes")
        if hasattr(reshaped_sizes, "cpu"):
            reshaped_sizes = reshaped_sizes.cpu()

        sam_device_inputs = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in sam_inputs.items()
        }
        with torch.no_grad():
            sam_outputs = sam_model(**sam_device_inputs, multimask_output=True)

        pred_masks_cpu = sam_outputs.pred_masks.detach().cpu()
        if "reshaped_input_sizes" in post_mask_sig.parameters and reshaped_sizes is not None:
            processed_masks = sam_processor.post_process_masks(pred_masks_cpu, orig_sizes, reshaped_sizes)[0]
        else:
            processed_masks = sam_processor.post_process_masks(pred_masks_cpu, orig_sizes)[0]

        if processed_masks.ndim == 3:
            processed_masks = processed_masks.unsqueeze(0)

        iou_scores = sam_outputs.iou_scores.detach().cpu().reshape(len(chunk_boxes), -1)

        for local_i, box in enumerate(chunk_boxes):
            global_i = start + local_i
            best_m_idx = int(torch.argmax(iou_scores[local_i]).item())
            sam_iou = round(float(iou_scores[local_i, best_m_idx].item()), 4)
            mask_bool = (processed_masks[local_i, best_m_idx] > 0).numpy().astype(bool)

            area_px = int(mask_bool.sum())
            if area_px == 0:
                continue

            union_mask |= mask_bool
            mask_u8 = (mask_bool.astype(np.uint8)) * 255

            ys, xs = np.nonzero(mask_bool)
            x_min, x_max = int(xs.min()), int(xs.max())
            y_min, y_max = int(ys.min()), int(ys.max())
            bw = max(1, x_max - x_min + 1)
            bh = max(1, y_max - y_min + 1)
            cx = int(round(float(xs.mean())))
            cy = int(round(float(ys.mean())))

            contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            perim_px = round(float(sum(cv2.arcLength(c, True) for c in contours)), 2) if contours else 0.0
            polygon = _extract_svg_polygon(mask_u8)

            instances.append(
                {
                    "label": kept_labels[global_i],
                    "confidence": round(kept_scores[global_i], 4),
                    "sam_iou": sam_iou,
                    "bbox": [x_min, y_min, bw, bh],
                    "area_px": area_px,
                    "area_pct": round((area_px / total_px) * 100.0, 4),
                    "perimeter_px": perim_px,
                    "centroid": [cx, cy],
                    "polygon": polygon,
                    "_mask": mask_bool,
                }
            )

    # Sort by confidence descending and assign 1-based instance_id
    instances.sort(key=lambda item: item["confidence"], reverse=True)
    for idx, inst in enumerate(instances, start=1):
        inst["instance_id"] = idx

    return instances, union_mask


def _render_segmentation_artifacts(
    orig_rgb: np.ndarray,
    instances: list[dict[str, Any]],
    classes: list[str],
) -> tuple[bytes, bytes]:
    """Produces (mask_rgba_png, annotated_overlay_png) from pure SAM 2.1 instance masks."""
    h, w = orig_rgb.shape[:2]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    class_color_map = {
        cls_name: CLASS_PALETTE[idx % len(CLASS_PALETTE)]
        for idx, cls_name in enumerate(classes)
    }

    annot_rgb = orig_rgb.astype(np.float32).copy()

    # Paint from lowest confidence to highest so high-confidence foreground masks sit cleanly on top
    for inst in reversed(instances):
        mask: np.ndarray = inst["_mask"]
        color = class_color_map.get(inst["label"], CLASS_PALETTE[inst["instance_id"] % len(CLASS_PALETTE)])
        rgba[mask, 0] = color[0]
        rgba[mask, 1] = color[1]
        rgba[mask, 2] = color[2]
        rgba[mask, 3] = 170

        annot_rgb[mask] = annot_rgb[mask] * 0.45 + np.array(color, dtype=np.float32) * 0.55

    annot_bgr = cv2.cvtColor(np.clip(annot_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

    for inst in instances:
        mask_u8 = (inst["_mask"].astype(np.uint8)) * 255
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        color_rgb = class_color_map.get(inst["label"], CLASS_PALETTE[inst["instance_id"] % len(CLASS_PALETTE)])
        color_bgr = (int(color_rgb[2]), int(color_rgb[1]), int(color_rgb[0]))
        cv2.drawContours(annot_bgr, contours, -1, (255, 255, 255), 2, lineType=cv2.LINE_AA)
        cv2.drawContours(annot_bgr, contours, -1, color_bgr, 1, lineType=cv2.LINE_AA)

        cx, cy = inst["centroid"]
        tag = f"#{inst['instance_id']}"
        cv2.putText(
            annot_bgr,
            tag,
            (max(4, cx - 10), min(h - 6, cy + 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (15, 23, 42),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            annot_bgr,
            tag,
            (max(4, cx - 10), min(h - 6, cy + 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    buf_rgba = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf_rgba, format="PNG")

    buf_overlay = io.BytesIO()
    Image.fromarray(cv2.cvtColor(annot_bgr, cv2.COLOR_BGR2RGB), mode="RGB").save(buf_overlay, format="PNG")
    return buf_rgba.getvalue(), buf_overlay.getvalue()


def validate_segmentation_input(store: ArtifactStore, req: ValidateRequest) -> ValidateResponse:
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


def run_vision_segmentation(store: ArtifactStore, req: PredictRequest) -> PredictResponse:
    t0 = time.perf_counter()
    warnings: list[str] = []
    try:
        ext = _ext_from_uri(req.input_uri)
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported image extension '{ext}'.")

        raw = store.download_bytes(req.input_uri)
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")

        max_side = int(req.parameters.get("max_side") if req.parameters.get("max_side") is not None else 2048)
        if max_side > 0 and max(pil_img.size) > max_side:
            scale = max_side / float(max(pil_img.size))
            new_sz = (int(round(pil_img.size[0] * scale)), int(round(pil_img.size[1] * scale)))
            pil_img = pil_img.resize(new_sz, resample=Image.Resampling.BICUBIC)
            warnings.append(f"Downscaled high-res image to {new_sz[0]}x{new_sz[1]} for real-time segmentation.")

        w_img, h_img = pil_img.size
        classes = _parse_prompt_classes(req.parameters.get("prompts"), req.context_notes)
        box_threshold = float(req.parameters.get("box_threshold") if req.parameters.get("box_threshold") is not None else 0.28)
        text_threshold = float(req.parameters.get("text_threshold") if req.parameters.get("text_threshold") is not None else 0.25)
        nms_threshold = float(req.parameters.get("nms_threshold") if req.parameters.get("nms_threshold") is not None else 0.45)

        device = "cpu" if req.hardware_bracket == "cpu" or not torch.cuda.is_available() else "cuda"

        instances, union_mask = _run_grounded_sam2_inference(
            pil_img=pil_img,
            classes=classes,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            nms_threshold=nms_threshold,
            device=device,
        )

        total_px = float(max(1, w_img * h_img))
        total_coverage_pct = round((float(union_mask.sum()) / total_px) * 100.0, 3)

        class_counts: dict[str, int] = {}
        for inst in instances:
            lbl = inst["label"]
            class_counts[lbl] = class_counts.get(lbl, 0) + 1

        orig_rgb = np.asarray(pil_img, dtype=np.uint8)
        mask_rgba_png, overlay_png = _render_segmentation_artifacts(orig_rgb, instances, classes)

        src_buf = io.BytesIO()
        pil_img.save(src_buf, format="PNG")

        prefix = req.output_prefix.strip("/")
        src_uri = store.upload_bytes(src_buf.getvalue(), f"{prefix}/source.png", content_type="image/png")
        rgba_uri = store.upload_bytes(mask_rgba_png, f"{prefix}/mask_rgba.png", content_type="image/png")
        overlay_uri = store.upload_bytes(overlay_png, f"{prefix}/overlay.png", content_type="image/png")

        # Write exact pixel metrology table to instances.parquet for DuckDB SQL & TabICLv2 chaining!
        if instances:
            inst_df = pl.DataFrame(
                [
                    {
                        "instance_id": inst["instance_id"],
                        "label": inst["label"],
                        "confidence": inst["confidence"],
                        "sam_iou": inst["sam_iou"],
                        "x": inst["bbox"][0],
                        "y": inst["bbox"][1],
                        "width": inst["bbox"][2],
                        "height": inst["bbox"][3],
                        "area_px": inst["area_px"],
                        "area_pct": inst["area_pct"],
                        "perimeter_px": inst["perimeter_px"],
                        "centroid_x": inst["centroid"][0],
                        "centroid_y": inst["centroid"][1],
                    }
                    for inst in instances
                ]
            )
        else:
            inst_df = pl.DataFrame(
                schema={
                    "instance_id": pl.Int64,
                    "label": pl.String,
                    "confidence": pl.Float64,
                    "sam_iou": pl.Float64,
                    "x": pl.Int64,
                    "y": pl.Int64,
                    "width": pl.Int64,
                    "height": pl.Int64,
                    "area_px": pl.Int64,
                    "area_pct": pl.Float64,
                    "perimeter_px": pl.Float64,
                    "centroid_x": pl.Int64,
                    "centroid_y": pl.Int64,
                }
            )
            warnings.append(
                f"No instances matched prompts {classes} above box_threshold={box_threshold:.2f}. "
                "Try lowering box_threshold (e.g. 0.18) or simplifying the noun prompt."
            )

        pq_buf = io.BytesIO()
        inst_df.write_parquet(pq_buf)
        pq_uri = store.upload_bytes(
            pq_buf.getvalue(),
            f"{prefix}/instances.parquet",
            content_type="application/octet-stream",
        )

        canvas_instances = [
            {
                "instance_id": inst["instance_id"],
                "label": inst["label"],
                "confidence": inst["confidence"],
                "sam_iou": inst["sam_iou"],
                "bbox": inst["bbox"],
                "area_px": inst["area_px"],
                "area_pct": inst["area_pct"],
                "perimeter_px": inst["perimeter_px"],
                "centroid": inst["centroid"],
                "polygon": inst["polygon"],
            }
            for inst in instances
        ]

        summary_top = [
            SegmentedInstanceSummary(
                instance_id=inst["instance_id"],
                label=inst["label"],
                confidence=inst["confidence"],
                sam_iou=inst["sam_iou"],
                bbox=inst["bbox"],
                area_px=inst["area_px"],
                area_pct=inst["area_pct"],
                centroid=inst["centroid"],
            )
            for inst in instances[:15]
        ]

        model_label = "Grounded SAM 2.1 (Grounding DINO Base + SAM 2.1 Hiera-Small)"
        class_colors = {
            cls_name: f"rgb({CLASS_PALETTE[idx % len(CLASS_PALETTE)][0]}, {CLASS_PALETTE[idx % len(CLASS_PALETTE)][1]}, {CLASS_PALETTE[idx % len(CLASS_PALETTE)][2]})"
            for idx, cls_name in enumerate(classes)
        }

        canvas_uri = store.put_json(
            {
                "chart_type": "vision_segmentation",
                "model_used": model_label,
                "prompts": classes,
                "class_colors": class_colors,
                "total_instances": len(instances),
                "class_counts": class_counts,
                "total_coverage_pct": total_coverage_pct,
                "box_threshold": box_threshold,
                "image_width": w_img,
                "image_height": h_img,
                "source_image_uri": src_uri,
                "mask_rgba_uri": rgba_uri,
                "overlay_png_uri": overlay_uri,
                "instances_parquet_uri": pq_uri,
                "instances": canvas_instances,
            },
            f"{prefix}/canvas.json",
        )

        summary = VisionSegmentationSummary(
            model_used=model_label,
            prompts=classes,
            total_instances=len(instances),
            class_counts=class_counts,
            total_coverage_pct=total_coverage_pct,
            box_threshold=box_threshold,
            instances_parquet_uri=pq_uri,
            source_image_uri=src_uri,
            mask_rgba_uri=rgba_uri,
            overlay_png_uri=overlay_uri,
            top_instances=summary_top,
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
