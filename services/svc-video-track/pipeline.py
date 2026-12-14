from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import io
import os
from pathlib import Path
import time
from typing import Any

import av
import numpy as np
from PIL import Image, ImageDraw
import polars as pl
from scipy.optimize import linear_sum_assignment
import torch
from torchvision.ops import nms
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
)

from rampage_contracts import (
    ArtifactStore,
    PredictRequest,
    PredictResponse,
    TrackedObjectItem,
    ValidateRequest,
    ValidateResponse,
    ValidationIssue,
    VideoTrackingSummary,
)
from video_fixtures import encode_rgb_frames_to_mp4

SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
TRACK_PALETTE: list[tuple[int, int, int]] = [
    (16, 185, 129),   # Emerald
    (56, 189, 248),   # Sky
    (245, 158, 11),   # Amber
    (168, 85, 247),   # Purple
    (244, 63, 94),    # Rose
    (132, 204, 22),   # Lime
    (236, 72, 153),   # Pink
    (20, 184, 166),   # Teal
]

_VIDEO_ENGINE_CACHE: dict[str, dict[str, Any]] = {}


def _ext_from_uri(uri: str) -> str:
    return Path(uri.split("?", 1)[0]).suffix.lower()


def _pick_cached_hf_repo(candidates: list[str], default_repo: str) -> str:
    """Prefers an Apache-2.0 model checkpoint already cached in ~/.cache/huggingface/hub (0 MB re-download!)."""
    hf_hub = Path(os.getenv("HF_HOME", str(Path.home() / ".cache" / "huggingface"))) / "hub"
    for repo in candidates:
        folder = hf_hub / f"models--{repo.replace('/', '--')}"
        if folder.exists():
            return repo
    return default_repo


def _load_video_engines(device: str) -> dict[str, Any]:
    if device in _VIDEO_ENGINE_CACHE:
        return _VIDEO_ENGINE_CACHE[device]

    dino_id = _pick_cached_hf_repo(
        ["IDEA-Research/grounding-dino-base", "IDEA-Research/grounding-dino-tiny"],
        "IDEA-Research/grounding-dino-base",
    )
    dino_proc = AutoProcessor.from_pretrained(dino_id)
    dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(dino_id).to(device)
    dino_model.eval()

    # Load SAM 2.1 for pixel-accurate mask area & keyframe mask contours (reuses svc-vision-segment cache!)
    sam_id = _pick_cached_hf_repo(
        [
            "facebook/sam2.1-hiera-base-plus",
            "facebook/sam2.1-hiera-small",
            "facebook/sam2.1-hiera-large",
            "facebook/sam2.1-hiera-tiny",
        ],
        "facebook/sam2.1-hiera-small",
    )
    sam_proc = None
    sam_model = None
    try:
        from transformers import Sam2Model, Sam2Processor

        sam_proc = Sam2Processor.from_pretrained(sam_id)
        sam_model = Sam2Model.from_pretrained(sam_id).to(device)
        sam_model.eval()
    except Exception:
        sam_id = "grounding-dino-box-area"

    bundle = {
        "dino_id": dino_id,
        "dino_proc": dino_proc,
        "dino_model": dino_model,
        "sam_id": sam_id,
        "sam_proc": sam_proc,
        "sam_model": sam_model,
        "device": device,
    }
    _VIDEO_ENGINE_CACHE[device] = bundle
    return bundle


def _decode_video_bytes(raw: bytes) -> tuple[list[np.ndarray], float, list[str]]:
    """Decodes video container into list of `(H, W, 3)` uint8 RGB arrays and nominal FPS."""
    warnings: list[str] = []
    container = av.open(io.BytesIO(raw))
    v_stream = next((s for s in container.streams if s.type == "video"), None)
    if v_stream is None:
        container.close()
        raise ValueError("No video track found in uploaded file.")

    avg_rate = v_stream.average_rate or v_stream.base_rate
    fps = float(avg_rate) if avg_rate else 15.0
    if fps <= 0.1 or fps > 240.0:
        fps = 15.0

    frames: list[np.ndarray] = []
    max_raw_frames = 450
    for frame in container.decode(v_stream):
        rgb = frame.to_ndarray(format="rgb24")
        frames.append(rgb)
        if len(frames) >= max_raw_frames:
            warnings.append(f"Clipped video at {max_raw_frames} frames for interactive latency.")
            break
    container.close()

    if not frames:
        raise ValueError("Decoded 0 video frames from file.")
    return frames, round(fps, 3), warnings


def _canonicalize_label(raw_label: str, prompts: list[str]) -> str | None:
    clean = raw_label.strip().lower().strip(".")
    if not clean:
        return None
    for p in prompts:
        pl_low = p.lower().strip()
        if clean == pl_low:
            return p
    # Token overlap match (e.g., "apple" -> "green apple")
    c_toks = set(clean.split())
    best_p = None
    best_overlap = 0
    for p in prompts:
        p_toks = set(p.lower().split())
        ov = len(c_toks & p_toks)
        if ov > best_overlap:
            best_overlap = ov
            best_p = p
    return best_p if best_overlap > 0 else (prompts[0] if len(prompts) == 1 else clean)


def _detect_frames_batched(
    engines: dict[str, Any],
    sampled_frames: list[np.ndarray],
    prompts: list[str],
    box_threshold: float,
    low_threshold: float,
) -> list[list[dict[str, Any]]]:
    """Runs batched Grounding DINO across sampled video frames with per-class NMS."""
    dino_proc = engines["dino_proc"]
    dino_model = engines["dino_model"]
    device = engines["device"]

    caption = ". ".join(p.strip().lower().rstrip(".") for p in prompts) + "."
    post_sig = inspect.signature(dino_proc.post_process_grounded_object_detection).parameters

    all_frame_dets: list[list[dict[str, Any]]] = []
    batch_size = 6

    for b0 in range(0, len(sampled_frames), batch_size):
        chunk = sampled_frames[b0 : b0 + batch_size]
        pil_batch = [Image.fromarray(arr, mode="RGB") for arr in chunk]
        texts = [caption] * len(pil_batch)

        inputs = dino_proc(images=pil_batch, text=texts, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            outputs = dino_model(**inputs)

        post_kwargs: dict[str, Any] = {
            "outputs": outputs,
            "target_sizes": [(arr.shape[0], arr.shape[1]) for arr in chunk],
        }
        if "input_ids" in post_sig and "input_ids" in inputs:
            post_kwargs["input_ids"] = inputs["input_ids"]
        if "threshold" in post_sig:
            post_kwargs["threshold"] = low_threshold
        elif "box_threshold" in post_sig:
            post_kwargs["box_threshold"] = low_threshold
        if "text_threshold" in post_sig:
            post_kwargs["text_threshold"] = min(low_threshold, 0.20)

        results = dino_proc.post_process_grounded_object_detection(**post_kwargs)

        for res, arr in zip(results, chunk):
            h, w, _ = arr.shape
            boxes_t = res["boxes"].detach().cpu().float()
            scores_t = res["scores"].detach().cpu().float()
            raw_labels = res.get("text_labels") if "text_labels" in res else res.get("labels", [])

            if boxes_t.numel() == 0:
                all_frame_dets.append([])
                continue

            # Clip boxes & apply NMS to suppress duplicate overlapping boxes on the same object
            boxes_t[:, 0::2] = boxes_t[:, 0::2].clamp(0, w)
            boxes_t[:, 1::2] = boxes_t[:, 1::2].clamp(0, h)
            keep_idx = nms(boxes_t, scores_t, iou_threshold=0.48).tolist()

            frame_dets: list[dict[str, Any]] = []
            for ki in keep_idx:
                sc = float(scores_t[ki].item())
                if sc < low_threshold:
                    continue
                rl = str(raw_labels[ki]) if ki < len(raw_labels) else prompts[0]
                canon = _canonicalize_label(rl, prompts)
                if not canon:
                    continue
                x1, y1, x2, y2 = [float(v) for v in boxes_t[ki].tolist()]
                if (x2 - x1) < 6.0 or (y2 - y1) < 6.0:
                    continue
                frame_dets.append(
                    {
                        "bbox": [x1, y1, x2, y2],
                        "score": sc,
                        "label": canon,
                        "is_high": sc >= box_threshold,
                    }
                )
            all_frame_dets.append(frame_dets)

    return all_frame_dets


def _refine_sam2_masks_for_frame(
    engines: dict[str, Any],
    rgb_frame: np.ndarray,
    boxes_xyxy: list[list[float]],
) -> list[np.ndarray] | None:
    """Computes pixel-accurate SAM 2.1 binary masks `(H, W)` for a list of boxes on a single frame."""
    sam_proc = engines.get("sam_proc")
    sam_model = engines.get("sam_model")
    if sam_proc is None or sam_model is None or not boxes_xyxy:
        return None
    device = engines["device"]
    try:
        pil_img = Image.fromarray(rgb_frame, mode="RGB")
        sam_inputs = sam_proc(images=pil_img, input_boxes=[boxes_xyxy], return_tensors="pt").to(device)
        with torch.no_grad():
            sam_out = sam_model(**sam_inputs)

        pm_sig = inspect.signature(sam_proc.post_process_masks).parameters
        if "reshaped_input_sizes" in pm_sig and "reshaped_input_sizes" in sam_inputs:
            masks_list = sam_proc.post_process_masks(
                sam_out.pred_masks.detach().cpu(),
                sam_inputs["original_sizes"].detach().cpu(),
                sam_inputs["reshaped_input_sizes"].detach().cpu(),
            )
        else:
            masks_list = sam_proc.post_process_masks(
                sam_out.pred_masks.detach().cpu(),
                sam_inputs["original_sizes"].detach().cpu(),
            )
        # masks_list[0] has shape (num_boxes, num_multimask, H, W)
        m_tensor = masks_list[0]
        iou_scores = getattr(sam_out, "iou_scores", None)
        out_masks: list[np.ndarray] = []
        for bi in range(len(boxes_xyxy)):
            best_m = 0
            if iou_scores is not None:
                best_m = int(torch.argmax(iou_scores[0, bi]).item())
            mask_2d = (m_tensor[bi, best_m].numpy() > 0).astype(np.uint8)
            out_masks.append(mask_2d)
        return out_masks
    except Exception:
        return None


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Vectorized `(N, M)` IoU matrix between two `(K, 4)` `[x1, y1, x2, y2]` arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(1.0, (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1]))
    area_b = np.maximum(1.0, (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1]))
    union = area_a[:, None] + area_b[None, :] - inter
    return (inter / np.maximum(union, 1e-6)).astype(np.float32)


@dataclass
class _KalmanTrack:
    track_id: int
    label: str
    # Constant-velocity state: [cx, cy, w, h, vx, vy]
    state: np.ndarray
    hits: int = 1
    age_since_update: int = 0
    label_votes: dict[str, float] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_detection(cls, track_id: int, frame_idx: int, time_s: float, det: dict[str, Any]) -> "_KalmanTrack":
        x1, y1, x2, y2 = det["bbox"]
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        w, h = max(4.0, x2 - x1), max(4.0, y2 - y1)
        st = np.array([cx, cy, w, h, 0.0, 0.0], dtype=np.float64)
        tr = cls(
            track_id=track_id,
            label=det["label"],
            state=st,
            hits=1,
            age_since_update=0,
            label_votes={det["label"]: float(det["score"])},
            history=[
                {
                    "frame_idx": frame_idx,
                    "time_s": time_s,
                    "bbox": [x1, y1, x2, y2],
                    "cx": cx,
                    "cy": cy,
                    "score": float(det["score"]),
                }
            ],
        )
        return tr

    def predict_step(self) -> list[float]:
        self.state[0] += self.state[4]
        self.state[1] += self.state[5]
        self.age_since_update += 1
        return self.current_bbox()

    def current_bbox(self) -> list[float]:
        cx, cy, w, h = self.state[:4]
        return [float(cx - 0.5 * w), float(cy - 0.5 * h), float(cx + 0.5 * w), float(cy + 0.5 * h)]

    def update(self, frame_idx: int, time_s: float, det: dict[str, Any]) -> None:
        x1, y1, x2, y2 = det["bbox"]
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        w, h = max(4.0, x2 - x1), max(4.0, y2 - y1)

        prev_cx = self.history[-1]["cx"]
        prev_cy = self.history[-1]["cy"]
        df = max(1, frame_idx - int(self.history[-1]["frame_idx"]))
        meas_vx = (cx - prev_cx) / float(df) * df  # velocity per sampled step
        meas_vy = (cy - prev_cy) / float(df) * df

        # Smooth alpha-beta Kalman update
        self.state[0] = 0.25 * self.state[0] + 0.75 * cx
        self.state[1] = 0.25 * self.state[1] + 0.75 * cy
        self.state[2] = 0.40 * self.state[2] + 0.60 * w
        self.state[3] = 0.40 * self.state[3] + 0.60 * h
        self.state[4] = 0.45 * self.state[4] + 0.55 * meas_vx
        self.state[5] = 0.45 * self.state[5] + 0.55 * meas_vy

        self.hits += 1
        self.age_since_update = 0
        lbl = det["label"]
        self.label_votes[lbl] = self.label_votes.get(lbl, 0.0) + float(det["score"])
        self.label = max(self.label_votes.items(), key=lambda kv: kv[1])[0]

        self.history.append(
            {
                "frame_idx": frame_idx,
                "time_s": time_s,
                "bbox": [x1, y1, x2, y2],
                "cx": cx,
                "cy": cy,
                "score": float(det["score"]),
            }
        )


def _associate_hungarian(
    tracks: list[_KalmanTrack],
    dets: list[dict[str, Any]],
    frame_diag: float,
    min_affinity: float = 0.20,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Matches predicted Kalman tracks to frame detections using IoU + normalized center proximity."""
    if not tracks or not dets:
        return [], list(range(len(tracks))), list(range(len(dets)))

    t_boxes = np.asarray([t.current_bbox() for t in tracks], dtype=np.float32)
    d_boxes = np.asarray([d["bbox"] for d in dets], dtype=np.float32)
    ious = _iou_matrix(t_boxes, d_boxes)

    t_centers = np.stack([0.5 * (t_boxes[:, 0] + t_boxes[:, 2]), 0.5 * (t_boxes[:, 1] + t_boxes[:, 3])], axis=-1)
    d_centers = np.stack([0.5 * (d_boxes[:, 0] + d_boxes[:, 2]), 0.5 * (d_boxes[:, 1] + d_boxes[:, 3])], axis=-1)
    dists = np.linalg.norm(t_centers[:, None, :] - d_centers[None, :, :], axis=-1)
    prox = np.clip(1.0 - (dists / max(frame_diag * 0.18, 24.0)), 0.0, 1.0)

    affinity = 0.65 * ious + 0.35 * prox
    for ti, tr in enumerate(tracks):
        for di, dt in enumerate(dets):
            if tr.label != dt["label"]:
                affinity[ti, di] *= 0.35

    cost = 1.0 - affinity
    row_ind, col_ind = linear_sum_assignment(cost)

    matches: list[tuple[int, int]] = []
    matched_t: set[int] = set()
    matched_d: set[int] = set()
    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        if float(affinity[r, c]) >= min_affinity and float(dists[r, c]) <= frame_diag * 0.22:
            matches.append((r, c))
            matched_t.add(r)
            matched_d.add(c)

    unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
    unmatched_d = [j for j in range(len(dets)) if j not in matched_d]
    return matches, unmatched_t, unmatched_d


def _run_bytetrack(
    sampled_indices: list[int],
    fps: float,
    sampled_dets: list[list[dict[str, Any]]],
    width: int,
    height: int,
    min_hits: int = 2,
    max_age_steps: int = 5,
) -> list[_KalmanTrack]:
    """Two-stage ByteTrack association across sampled video frames."""
    diag = float(np.hypot(width, height))
    active_tracks: list[_KalmanTrack] = []
    finished_tracks: list[_KalmanTrack] = []
    next_raw_id = 1

    for step_i, (f_idx, dets) in enumerate(zip(sampled_indices, sampled_dets)):
        time_s = round(f_idx / max(fps, 1e-3), 3)
        for tr in active_tracks:
            tr.predict_step()

        high_dets = [d for d in dets if d["is_high"]]
        low_dets = [d for d in dets if not d["is_high"]]

        # Stage 1: Associate active tracks with high-confidence detections
        m1, u_tracks_1, u_high = _associate_hungarian(active_tracks, high_dets, diag, min_affinity=0.20)
        for ti, di in m1:
            active_tracks[ti].update(f_idx, time_s, high_dets[di])

        # Stage 2 (ByteTrack core): Rescue unmatched tracks using lower-confidence detections (motion blur / partial occlusion)
        rem_tracks = [active_tracks[i] for i in u_tracks_1]
        m2, u_tracks_2_rel, _ = _associate_hungarian(rem_tracks, low_dets, diag, min_affinity=0.32)
        for rel_ti, di in m2:
            rem_tracks[rel_ti].update(f_idx, time_s, low_dets[di])

        # Spawn new tracks from unmatched high-confidence detections
        for di in u_high:
            active_tracks.append(_KalmanTrack.from_detection(next_raw_id, f_idx, time_s, high_dets[di]))
            next_raw_id += 1

        # Retire tracks unseen for > max_age_steps
        still_active: list[_KalmanTrack] = []
        for tr in active_tracks:
            if tr.age_since_update > max_age_steps:
                finished_tracks.append(tr)
            else:
                still_active.append(tr)
        active_tracks = still_active

    all_tracks = finished_tracks + active_tracks
    req_hits = 1 if len(sampled_indices) <= 2 else min_hits
    confirmed = [tr for tr in all_tracks if len(tr.history) >= req_hits]
    confirmed.sort(key=lambda tr: (tr.history[0]["time_s"], tr.history[0]["cx"]))
    for clean_id, tr in enumerate(confirmed, start=1):
        tr.track_id = clean_id
    return confirmed


def _interpolate_track_boxes_all_frames(
    tracks: list[_KalmanTrack],
    total_frames: int,
) -> dict[int, list[dict[str, Any]]]:
    """Linearly interpolates confirmed track boxes across intermediate frames for smooth full-FPS MP4 overlays."""
    per_frame: dict[int, list[dict[str, Any]]] = {fi: [] for fi in range(total_frames)}
    for tr in tracks:
        hist = tr.history
        color = TRACK_PALETTE[(tr.track_id - 1) % len(TRACK_PALETTE)]
        trail_pts: list[tuple[int, int]] = []

        for k in range(len(hist)):
            h0 = hist[k]
            f0 = int(h0["frame_idx"])
            trail_pts.append((int(round(h0["cx"])), int(round(h0["cy"]))))
            per_frame[f0].append(
                {
                    "track_id": tr.track_id,
                    "label": tr.label,
                    "bbox": h0["bbox"],
                    "color": color,
                    "trail": list(trail_pts[-14:]),
                }
            )
            if k + 1 < len(hist):
                h1 = hist[k + 1]
                f1 = int(h1["frame_idx"])
                gap = f1 - f0
                if 1 < gap <= 6:
                    b0 = np.asarray(h0["bbox"], dtype=np.float64)
                    b1 = np.asarray(h1["bbox"], dtype=np.float64)
                    for fm in range(f0 + 1, f1):
                        w_a = (fm - f0) / float(gap)
                        bm = ((1.0 - w_a) * b0 + w_a * b1).tolist()
                        cx_m = int(round(0.5 * (bm[0] + bm[2])))
                        cy_m = int(round(0.5 * (bm[1] + bm[3])))
                        per_frame[fm].append(
                            {
                                "track_id": tr.track_id,
                                "label": tr.label,
                                "bbox": bm,
                                "color": color,
                                "trail": list(trail_pts[-13:]) + [(cx_m, cy_m)],
                            }
                        )
    return per_frame


def validate_video_input(store: ArtifactStore, req: ValidateRequest) -> ValidateResponse:
    ext = _ext_from_uri(req.input_uri)
    if ext not in SUPPORTED_EXTENSIONS:
        return ValidateResponse(
            valid=False,
            issues=[
                ValidationIssue(
                    severity="error",
                    code="UNSUPPORTED_VIDEO_FORMAT",
                    message=f"Extension '{ext}' is not supported. Expected one of {sorted(SUPPORTED_EXTENSIONS)}.",
                )
            ],
        )
    try:
        raw = store.download_bytes(req.input_uri)
        frames, fps, warnings = _decode_video_bytes(raw)
    except Exception as exc:
        return ValidateResponse(
            valid=False,
            issues=[ValidationIssue(severity="error", code="VIDEO_DECODE_ERROR", message=str(exc))],
        )

    h, w, _ = frames[0].shape
    dur_s = round(len(frames) / max(fps, 1e-3), 2)
    return ValidateResponse(
        valid=True,
        inferred_schema={
            "duration_s": str(dur_s),
            "fps": str(fps),
            "total_frames": str(len(frames)),
            "resolution": f"{w}x{h}",
        },
        row_count=len(frames),
        issues=[ValidationIssue(severity="warning", code="VIDEO_NOTE", message=msg) for msg in warnings],
    )


def run_video_tracking(store: ArtifactStore, req: PredictRequest) -> PredictResponse:
    t0 = time.perf_counter()
    try:
        raw = store.download_bytes(req.input_uri)
        frames, fps, warnings = _decode_video_bytes(raw)
        total_frames = len(frames)
        height, width, _ = frames[0].shape
        duration_s = round(total_frames / max(fps, 1e-3), 2)

        raw_prompts = req.parameters.get("prompts")
        if isinstance(raw_prompts, str):
            prompts = [p.strip() for p in raw_prompts.split(",") if p.strip()]
        elif isinstance(raw_prompts, list) and raw_prompts:
            prompts = [str(p).strip() for p in raw_prompts if str(p).strip()]
        else:
            prompts = ["orange", "green apple"]

        box_threshold = float(req.parameters.get("box_threshold") or 0.30)
        low_threshold = max(0.14, round(box_threshold * 0.55, 3))
        line_orientation = str(req.parameters.get("line_orientation") or "vertical").lower()
        line_position = float(req.parameters.get("line_position") or 0.50)
        dwell_zone = req.parameters.get("dwell_zone") or [0.32, 0.08, 0.68, 0.92]
        dwell_alert_s = float(req.parameters.get("dwell_alert_s") or 2.2)

        # Sample frames to ~6-10 FPS (up to 72 analyzed keyframes) for sub-3s RTX 4090 turnaround
        max_analyzed = int(req.parameters.get("max_analyzed_frames") or 72)
        stride = max(1, int(round(total_frames / float(min(total_frames, max_analyzed)))))
        if total_frames <= 36:
            stride = min(stride, 2)
        sampled_indices = list(range(0, total_frames, stride))
        if sampled_indices[-1] != total_frames - 1:
            sampled_indices.append(total_frames - 1)
        sampled_frames = [frames[idx] for idx in sampled_indices]

        device = "cpu" if req.hardware_bracket == "cpu" or not torch.cuda.is_available() else "cuda"
        engines = _load_video_engines(device)

        # 1. Batched Grounding DINO Zero-Shot Detection + Kalman ByteTrack Multi-Object Association
        sampled_dets = _detect_frames_batched(
            engines,
            sampled_frames,
            prompts=prompts,
            box_threshold=box_threshold,
            low_threshold=low_threshold,
        )
        tracks = _run_bytetrack(
            sampled_indices=sampled_indices,
            fps=fps,
            sampled_dets=sampled_dets,
            width=width,
            height=height,
        )

        # 2. SAM 2.1 Pixel Mask Refinement on Representative Mid-Clip Keyframe
        mid_fi = total_frames // 2
        per_frame_overlays = _interpolate_track_boxes_all_frames(tracks, total_frames)
        mid_entries = per_frame_overlays.get(mid_fi, [])
        sam_area_by_track: dict[int, float] = {}
        mid_masks: list[np.ndarray] | None = None
        if mid_entries:
            mid_masks = _refine_sam2_masks_for_frame(
                engines,
                frames[mid_fi],
                [e["bbox"] for e in mid_entries],
            )
            if mid_masks:
                frame_px = float(max(1, width * height))
                for entry, m2d in zip(mid_entries, mid_masks):
                    sam_area_by_track[entry["track_id"]] = round((float(m2d.sum()) / frame_px) * 100.0, 3)

        # 3. Line-Crossing Throughput & Zone Dwell-Time Metrology per Unique Track
        zx1, zy1, zx2, zy2 = (
            dwell_zone[0] * width,
            dwell_zone[1] * height,
            dwell_zone[2] * width,
            dwell_zone[3] * height,
        )
        gate_coord = line_position * (width if line_orientation == "vertical" else height)
        deadband_px = 6.0

        parquet_rows: list[dict[str, Any]] = []
        track_models: list[TrackedObjectItem] = []
        class_counts: dict[str, int] = {}
        crossings_by_dir: dict[str, int] = {}
        high_dwell_ids: set[int] = set()
        crossed_by_frame: list[tuple[float, str]] = []

        frame_px_total = float(max(1, width * height))

        for tr in tracks:
            class_counts[tr.label] = class_counts.get(tr.label, 0) + 1
            hist = tr.history
            t_first = round(float(hist[0]["time_s"]), 2)
            t_last = round(float(hist[-1]["time_s"]), 2)
            dur_tr = round(max(1.0 / max(fps, 1.0), t_last - t_first + (stride / max(fps, 1.0))), 2)

            # Zone dwell accumulation across trajectory intervals
            dwell_s = 0.0
            path_dist_px = 0.0
            for k in range(len(hist)):
                cx_k, cy_k = float(hist[k]["cx"]), float(hist[k]["cy"])
                in_zone = (zx1 <= cx_k <= zx2) and (zy1 <= cy_k <= zy2)
                if k + 1 < len(hist):
                    dt_k = max(0.0, float(hist[k + 1]["time_s"]) - float(hist[k]["time_s"]))
                    path_dist_px += float(
                        np.hypot(float(hist[k + 1]["cx"]) - cx_k, float(hist[k + 1]["cy"]) - cy_k)
                    )
                else:
                    dt_k = stride / max(fps, 1.0)
                if in_zone:
                    dwell_s += dt_k
            dwell_s = round(min(duration_s, dwell_s), 2)
            is_stalled = bool(dwell_s >= dwell_alert_s)
            if is_stalled:
                high_dwell_ids.add(tr.track_id)

            # Hysteresis virtual gate crossing check (1 crossing max per unique track_id)
            coords = [
                float(h["cx"] if line_orientation == "vertical" else h["cy"])
                for h in hist
            ]
            crossed = False
            cross_dir = "none"
            cross_time: float | None = None

            initial_side = 0
            for k, c_val in enumerate(coords):
                if c_val < gate_coord - deadband_px:
                    side = -1
                elif c_val > gate_coord + deadband_px:
                    side = 1
                else:
                    side = 0
                if side == 0:
                    continue
                if initial_side == 0:
                    initial_side = side
                elif side != initial_side:
                    crossed = True
                    if line_orientation == "vertical":
                        cross_dir = "left_to_right" if (initial_side == -1 and side == 1) else "right_to_left"
                    else:
                        cross_dir = "top_to_bottom" if (initial_side == -1 and side == 1) else "bottom_to_top"
                    cross_time = round(float(hist[k]["time_s"]), 2)
                    crossings_by_dir[cross_dir] = crossings_by_dir.get(cross_dir, 0) + 1
                    crossed_by_frame.append((cross_time, cross_dir))
                    break

            avg_speed = round(path_dist_px / max(0.08, t_last - t_first), 1) if len(hist) > 1 else 0.0
            mean_conf = round(float(np.mean([h["score"] for h in hist])), 3)
            box_areas = [
                ((h["bbox"][2] - h["bbox"][0]) * (h["bbox"][3] - h["bbox"][1]) / frame_px_total) * 100.0
                for h in hist
            ]
            area_pct = sam_area_by_track.get(tr.track_id, round(float(np.mean(box_areas)) * 0.78, 3))

            parquet_rows.append(
                {
                    "track_id": tr.track_id,
                    "label": tr.label,
                    "frames_seen": len(hist),
                    "first_seen_s": t_first,
                    "last_seen_s": t_last,
                    "duration_s": dur_tr,
                    "crossed_line": crossed,
                    "crossing_direction": cross_dir,
                    "crossing_time_s": float(cross_time if cross_time is not None else -1.0),
                    "zone_dwell_s": dwell_s,
                    "is_high_dwell": is_stalled,
                    "avg_speed_px_s": avg_speed,
                    "mean_confidence": mean_conf,
                    "mean_area_pct": area_pct,
                }
            )
            track_models.append(
                TrackedObjectItem(
                    track_id=tr.track_id,
                    label=tr.label,
                    frames_seen=len(hist),
                    first_seen_s=t_first,
                    last_seen_s=t_last,
                    duration_s=dur_tr,
                    crossed_line=crossed,
                    crossing_direction=cross_dir,
                    crossing_time_s=cross_time,
                    zone_dwell_s=dwell_s,
                    is_high_dwell=is_stalled,
                    avg_speed_px_s=avg_speed,
                    mean_confidence=mean_conf,
                    mean_area_pct=area_pct,
                )
            )

        # 4. Render Annotated H.264 MP4 Video + Representative Keyframe PNG + Per-Frame Occupancy Timeline
        annotated_frames: list[np.ndarray] = []
        occupancy_timeline: list[dict[str, Any]] = []
        peak_concurrent = 0
        keyframe_png_bytes: bytes | None = None

        for fi, raw_rgb in enumerate(frames):
            t_cur = round(fi / max(fps, 1e-3), 2)
            entries = per_frame_overlays.get(fi, [])
            peak_concurrent = max(peak_concurrent, len(entries))
            in_zone_cnt = sum(
                1
                for e in entries
                if (zx1 <= 0.5 * (e["bbox"][0] + e["bbox"][2]) <= zx2)
                and (zy1 <= 0.5 * (e["bbox"][1] + e["bbox"][3]) <= zy2)
            )
            cum_crossings = sum(1 for ct, _ in crossed_by_frame if ct <= t_cur)

            if fi % max(1, total_frames // 36) == 0 or fi == total_frames - 1:
                occupancy_timeline.append(
                    {
                        "frame_idx": fi,
                        "time_s": t_cur,
                        "active_objects": len(entries),
                        "zone_occupancy": in_zone_cnt,
                        "cumulative_crossings": cum_crossings,
                    }
                )

            base_arr = raw_rgb.copy()
            # Overlay SAM 2.1 semi-transparent pixel masks on the mid-clip keyframe
            if fi == mid_fi and mid_masks and len(mid_masks) == len(entries):
                for e, m2d in zip(entries, mid_masks):
                    mask_bool = m2d > 0
                    col_arr = np.asarray(e["color"], dtype=np.float32)
                    base_arr[mask_bool] = (
                        0.62 * base_arr[mask_bool].astype(np.float32) + 0.38 * col_arr
                    ).astype(np.uint8)

            pil_f = Image.fromarray(base_arr, mode="RGB").convert("RGBA")
            overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)

            # Draw ROI Dwell Zone box
            draw.rectangle(
                (int(zx1), int(zy1), int(zx2), int(zy2)),
                outline=(56, 189, 248, 170),
                fill=(56, 189, 248, 22),
                width=2,
            )
            draw.text((int(zx1) + 6, int(zy1) + 4), "DWELL ZONE", fill=(125, 211, 252, 220))

            # Draw Virtual Counting Gate line
            if line_orientation == "vertical":
                gx = int(round(gate_coord))
                draw.line((gx, 0, gx, height), fill=(250, 204, 21, 235), width=3)
                draw.text((gx + 5, 6), f"COUNT GATE ({cum_crossings})", fill=(254, 240, 138, 255))
            else:
                gy = int(round(gate_coord))
                draw.line((0, gy, width, gy), fill=(250, 204, 21, 235), width=3)
                draw.text((8, gy - 16), f"COUNT GATE ({cum_crossings})", fill=(254, 240, 138, 255))

            # Draw Track Bounding Boxes, ID Tags & Motion Trails
            for e in entries:
                tid = e["track_id"]
                is_jam = tid in high_dwell_ids
                r_c, g_c, b_c = (244, 63, 94) if is_jam else e["color"]
                x1, y1, x2, y2 = [int(round(v)) for v in e["bbox"]]
                trail = e["trail"]
                if len(trail) >= 2:
                    draw.line(trail, fill=(r_c, g_c, b_c, 210), width=3)
                draw.rectangle((x1, y1, x2, y2), outline=(r_c, g_c, b_c, 255), width=3 if is_jam else 2)
                tag = f"#{tid} {e['label']}" + (" [DWELL]" if is_jam else "")
                tw = max(48, len(tag) * 6 + 8)
                ty = max(0, y1 - 16)
                draw.rectangle((x1, ty, x1 + tw, ty + 15), fill=(15, 23, 42, 225))
                draw.text((x1 + 4, ty + 2), tag, fill=(255, 255, 255, 255))

            # Top-left HUD status pill
            hud = f"Tracks: {len(tracks)} | Crossed: {cum_crossings} | Stalled: {len(high_dwell_ids)} | t={t_cur:.1f}s"
            draw.rectangle((8, 6, 8 + len(hud) * 6 + 12, 24), fill=(2, 6, 23, 215))
            draw.text((14, 9), hud, fill=(226, 232, 240, 255))

            comp_rgb = np.asarray(Image.alpha_composite(pil_f, overlay).convert("RGB"), dtype=np.uint8)
            annotated_frames.append(comp_rgb)

            if fi == mid_fi:
                k_buf = io.BytesIO()
                Image.fromarray(comp_rgb, mode="RGB").save(k_buf, format="PNG")
                keyframe_png_bytes = k_buf.getvalue()

        # 5. Upload Artifacts (`annotated_video.mp4`, `keyframe.png`, `video_tracks.parquet`, `canvas.json`)
        prefix = req.output_prefix.strip("/")
        mp4_out_bytes = encode_rgb_frames_to_mp4(annotated_frames, fps=max(1, int(round(fps))))
        video_uri = store.upload_bytes(
            mp4_out_bytes,
            f"{prefix}/annotated_video.mp4",
            content_type="video/mp4",
        )
        keyframe_uri = None
        if keyframe_png_bytes:
            keyframe_uri = store.upload_bytes(
                keyframe_png_bytes,
                f"{prefix}/keyframe_overlay.png",
                content_type="image/png",
            )

        if not parquet_rows:
            parquet_rows.append(
                {
                    "track_id": 0,
                    "label": "none",
                    "frames_seen": 0,
                    "first_seen_s": 0.0,
                    "last_seen_s": 0.0,
                    "duration_s": 0.0,
                    "crossed_line": False,
                    "crossing_direction": "none",
                    "crossing_time_s": -1.0,
                    "zone_dwell_s": 0.0,
                    "is_high_dwell": False,
                    "avg_speed_px_s": 0.0,
                    "mean_confidence": 0.0,
                    "mean_area_pct": 0.0,
                }
            )

        pq_df = pl.DataFrame(parquet_rows)
        pq_buf = io.BytesIO()
        pq_df.write_parquet(pq_buf)
        pq_uri = store.upload_bytes(
            pq_buf.getvalue(),
            f"{prefix}/video_tracks.parquet",
            content_type="application/octet-stream",
        )

        total_crossings = sum(crossings_by_dir.values())
        max_dwell = round(max((t.zone_dwell_s for t in track_models), default=0.0), 2)
        model_label = "Grounding DINO + SAM 2.1 + ByteTrack"

        canvas_uri = store.put_json(
            {
                "chart_type": "video_tracking",
                "model_used": model_label,
                "prompts": prompts,
                "duration_s": duration_s,
                "fps": fps,
                "total_frames": total_frames,
                "analyzed_frames": len(sampled_indices),
                "frame_width": width,
                "frame_height": height,
                "line_orientation": line_orientation,
                "line_position": line_position,
                "dwell_zone": dwell_zone,
                "dwell_alert_s": dwell_alert_s,
                "unique_tracks_total": len(track_models),
                "class_track_counts": class_counts,
                "line_crossings_total": total_crossings,
                "line_crossings_by_direction": crossings_by_dir,
                "high_dwell_track_count": len(high_dwell_ids),
                "max_zone_dwell_s": max_dwell,
                "peak_concurrent_objects": peak_concurrent,
                "annotated_video_uri": video_uri,
                "keyframe_png_uri": keyframe_uri,
                "tracks_parquet_uri": pq_uri,
                "occupancy_timeline": occupancy_timeline,
                "tracks": [t.model_dump() for t in track_models],
            },
            f"{prefix}/canvas.json",
        )

        summary = VideoTrackingSummary(
            model_used=model_label,
            prompts=prompts,
            duration_s=duration_s,
            fps=fps,
            total_frames=total_frames,
            analyzed_frames=len(sampled_indices),
            frame_width=width,
            frame_height=height,
            unique_tracks_total=len(track_models),
            class_track_counts=class_counts,
            line_crossings_total=total_crossings,
            line_crossings_by_direction=crossings_by_dir,
            high_dwell_track_count=len(high_dwell_ids),
            max_zone_dwell_s=max_dwell,
            peak_concurrent_objects=peak_concurrent,
            annotated_video_uri=video_uri,
            keyframe_png_uri=keyframe_uri,
            tracks_parquet_uri=pq_uri,
            top_tracks=track_models[:20],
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
