from __future__ import annotations

import inspect
import io
import math
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("XFORMERS_DISABLED", "1")

import cv2
from moge.model.v2 import MoGeModel
import numpy as np
from PIL import Image
import polars as pl
import torch

from rampage_contracts import (
    ArtifactStore,
    Geometry3DSummary,
    Measurement3DPoint,
    PairMeasurement3D,
    PredictRequest,
    PredictResponse,
    ValidateRequest,
    ValidateResponse,
    ValidationIssue,
)

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
DEFAULT_MOGE2_REPO = "Ruicheng/moge-2-vitl-normal"
UI_GRID_MAX_SIDE = 96
PARQUET_GRID_MAX_SIDE = 80

_MODEL_CACHE: dict[tuple[str, str], MoGeModel] = {}


def _ext_from_uri(uri: str) -> str:
    return Path(uri.split("?", 1)[0]).suffix.lower()


def _load_moge2_model(device: str, repo_id: str = DEFAULT_MOGE2_REPO) -> MoGeModel:
    key = (device, repo_id)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    model = MoGeModel.from_pretrained(repo_id).to(device)
    model.eval()
    _MODEL_CACHE[key] = model
    return model


def _intrinsics_to_fov_deg(intrinsics: np.ndarray, width: int, height: int) -> tuple[float, float]:
    """Derives exact horizontal & vertical camera Field-of-View (degrees) from MoGe-2's 3x3 intrinsics matrix."""
    fx = float(intrinsics[0, 0])
    fy = float(intrinsics[1, 1])
    # MoGe-2 returns normalized intrinsics (cx ~ 0.5, fx = 0.5 / tan(fov_x / 2)); handle pixel intrinsics if > 10
    if fx > 10.0:
        fov_x = 2.0 * math.degrees(math.atan((width * 0.5) / max(fx, 1e-6)))
        fov_y = 2.0 * math.degrees(math.atan((height * 0.5) / max(fy, 1e-6)))
    else:
        fov_x = 2.0 * math.degrees(math.atan(0.5 / max(fx, 1e-6)))
        fov_y = 2.0 * math.degrees(math.atan(0.5 / max(fy, 1e-6)))
    return round(fov_x, 2), round(fov_y, 2)


def _render_geometry_visuals(
    depth: np.ndarray,
    normal: np.ndarray | None,
    mask: np.ndarray,
) -> tuple[bytes, bytes]:
    """Renders metric depth map (Turbo inverse-depth perceptual colormap) and camera-space RGB surface normal map."""
    h, w = depth.shape
    valid = mask & np.isfinite(depth) & (depth > 0)

    if np.any(valid):
        inv_d = np.zeros_like(depth, dtype=np.float32)
        inv_d[valid] = 1.0 / np.maximum(depth[valid], 1e-4)
        lo = float(np.percentile(inv_d[valid], 2.0))
        hi = float(np.percentile(inv_d[valid], 98.0))
        norm_inv = np.clip((inv_d - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
        turbo_bgr = cv2.applyColorMap((norm_inv * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
        depth_rgb = cv2.cvtColor(turbo_bgr, cv2.COLOR_BGR2RGB)
        depth_rgb[~valid] = (15, 23, 42)
    else:
        depth_rgb = np.zeros((h, w, 3), dtype=np.uint8)

    if normal is not None:
        # Standard camera-space normal RGB encoding: (+X right -> R, -Y up -> G, -Z towards camera -> B)
        n_vis = normal.copy()
        n_vis[..., 1] = -n_vis[..., 1]
        n_vis[..., 2] = -n_vis[..., 2]
        norm_u8 = np.clip((n_vis * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        norm_u8[~valid] = (15, 23, 42)
    else:
        norm_u8 = np.zeros((h, w, 3), dtype=np.uint8)

    buf_depth = io.BytesIO()
    Image.fromarray(depth_rgb, mode="RGB").save(buf_depth, format="PNG")

    buf_norm = io.BytesIO()
    Image.fromarray(norm_u8, mode="RGB").save(buf_norm, format="PNG")
    return buf_depth.getvalue(), buf_norm.getvalue()


def _evaluate_pair_measurements(
    raw_pairs: Any,
    points: np.ndarray,
    depth: np.ndarray,
    normal: np.ndarray | None,
) -> list[PairMeasurement3D]:
    if not isinstance(raw_pairs, list):
        return []

    h, w = depth.shape
    results: list[PairMeasurement3D] = []
    for idx, pair in enumerate(raw_pairs[:16], start=1):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        pa, pb = pair[0], pair[1]
        if not (isinstance(pa, (list, tuple)) and isinstance(pb, (list, tuple)) and len(pa) >= 2 and len(pb) >= 2):
            continue

        ax = int(np.clip(round(float(pa[0])), 0, w - 1))
        ay = int(np.clip(round(float(pa[1])), 0, h - 1))
        bx = int(np.clip(round(float(pb[0])), 0, w - 1))
        by = int(np.clip(round(float(pb[1])), 0, h - 1))

        xyz_a = points[ay, ax].astype(np.float64)
        xyz_b = points[by, bx].astype(np.float64)
        if not (np.all(np.isfinite(xyz_a)) and np.all(np.isfinite(xyz_b))):
            continue

        diff = xyz_b - xyz_a
        dist_m = round(float(np.linalg.norm(diff)), 4)

        norm_a_list: list[float] = []
        norm_b_list: list[float] = []
        angle_deg: float | None = None
        if normal is not None:
            na = normal[ay, ax].astype(np.float64)
            nb = normal[by, bx].astype(np.float64)
            na_norm = np.linalg.norm(na)
            nb_norm = np.linalg.norm(nb)
            if na_norm > 1e-5 and nb_norm > 1e-5:
                na /= na_norm
                nb /= nb_norm
                norm_a_list = [round(float(v), 4) for v in na]
                norm_b_list = [round(float(v), 4) for v in nb]
                cos_sim = float(np.clip(np.dot(na, nb), -1.0, 1.0))
                angle_deg = round(math.degrees(math.acos(cos_sim)), 2)

        results.append(
            PairMeasurement3D(
                point_a=Measurement3DPoint(
                    label=f"A{idx}",
                    pixel=[ax, ay],
                    xyz_m=[round(float(v), 4) for v in xyz_a],
                    depth_m=round(float(depth[ay, ax]), 4),
                    normal=norm_a_list,
                ),
                point_b=Measurement3DPoint(
                    label=f"B{idx}",
                    pixel=[bx, by],
                    xyz_m=[round(float(v), 4) for v in xyz_b],
                    depth_m=round(float(depth[by, bx]), 4),
                    normal=norm_b_list,
                ),
                distance_3d_m=dist_m,
                delta_xyz_m=[round(float(v), 4) for v in diff],
                surface_angle_deg=angle_deg,
            )
        )
    return results


def validate_geometry_input(store: ArtifactStore, req: ValidateRequest) -> ValidateResponse:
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


def run_geometry_3d(store: ArtifactStore, req: PredictRequest) -> PredictResponse:
    t0 = time.perf_counter()
    warnings: list[str] = []
    try:
        ext = _ext_from_uri(req.input_uri)
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported image extension '{ext}'.")

        raw = store.download_bytes(req.input_uri)
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")

        max_side = int(req.parameters.get("max_side") if req.parameters.get("max_side") is not None else 1280)
        if max_side > 0 and max(pil_img.size) > max_side:
            scale = max_side / float(max(pil_img.size))
            new_sz = (int(round(pil_img.size[0] * scale)), int(round(pil_img.size[1] * scale)))
            pil_img = pil_img.resize(new_sz, resample=Image.Resampling.BICUBIC)
            warnings.append(f"Resized high-res image to {new_sz[0]}x{new_sz[1]} prior to MoGe-2 inference.")

        w_img, h_img = pil_img.size
        orig_rgb = np.asarray(pil_img, dtype=np.uint8)

        device = "cpu" if req.hardware_bracket == "cpu" or not torch.cuda.is_available() else "cuda"
        repo_id = str(req.parameters.get("model_id") or DEFAULT_MOGE2_REPO)
        resolution_level = int(
            req.parameters.get("resolution_level") if req.parameters.get("resolution_level") is not None else 9
        )
        fov_x_override = req.parameters.get("fov_x_deg")

        model = _load_moge2_model(device=device, repo_id=repo_id)

        img_tensor = (
            torch.from_numpy(orig_rgb.astype(np.float32) / 255.0)
            .permute(2, 0, 1)
            .to(device=device, dtype=torch.float32)
        )

        infer_sig = inspect.signature(model.infer)
        infer_kwargs: dict[str, Any] = {}
        if "resolution_level" in infer_sig.parameters:
            infer_kwargs["resolution_level"] = resolution_level
        if "apply_mask" in infer_sig.parameters:
            infer_kwargs["apply_mask"] = True
        if "use_fp16" in infer_sig.parameters:
            infer_kwargs["use_fp16"] = device == "cuda"
        if fov_x_override is not None and "fov_x" in infer_sig.parameters:
            infer_kwargs["fov_x"] = float(fov_x_override)

        with torch.no_grad():
            raw_out = model.infer(img_tensor, **infer_kwargs)

        out_np = {
            k: (v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v))
            for k, v in raw_out.items()
            if v is not None
        }

        points = out_np["points"].astype(np.float32)       # (H, W, 3) meters
        depth = out_np["depth"].astype(np.float32)         # (H, W) meters
        mask = out_np["mask"].astype(bool)                 # (H, W)
        normal = out_np.get("normal")
        if normal is not None:
            normal = normal.astype(np.float32)             # (H, W, 3) unit vectors
        intrinsics = out_np["intrinsics"].astype(np.float64)

        valid = mask & np.isfinite(depth) & (depth > 0) & np.all(np.isfinite(points), axis=-1)
        valid_count = int(valid.sum())
        total_px = float(max(1, h_img * w_img))
        valid_mask_pct = round((valid_count / total_px) * 100.0, 2)

        if valid_count == 0:
            raise RuntimeError("MoGe-2 predicted 0 finite valid 3D surface pixels.")

        valid_depths = depth[valid]
        depth_min_m = round(float(valid_depths.min()), 4)
        depth_median_m = round(float(np.median(valid_depths)), 4)
        depth_p95_m = round(float(np.percentile(valid_depths, 95.0)), 4)
        depth_max_m = round(float(valid_depths.max()), 4)
        fov_x_deg, fov_y_deg = _intrinsics_to_fov_deg(intrinsics, w_img, h_img)

        measurements = _evaluate_pair_measurements(
            req.parameters.get("measure_pairs"),
            points=points,
            depth=depth,
            normal=normal,
        )

        depth_png, normal_png = _render_geometry_visuals(depth, normal, valid)
        src_buf = io.BytesIO()
        pil_img.save(src_buf, format="PNG")

        prefix = req.output_prefix.strip("/")
        src_uri = store.upload_bytes(src_buf.getvalue(), f"{prefix}/source.png", content_type="image/png")
        depth_uri = store.upload_bytes(depth_png, f"{prefix}/depth_turbo.png", content_type="image/png")
        normal_uri = store.upload_bytes(normal_png, f"{prefix}/normal_rgb.png", content_type="image/png")

        # Build points_3d.parquet on a clean regular spatial grid for DuckDB SQL metric 3D analytics!
        p_scale = min(1.0, PARQUET_GRID_MAX_SIDE / float(max(w_img, h_img)))
        pw = max(16, int(round(w_img * p_scale)))
        ph = max(16, int(round(h_img * p_scale)))
        ys_pq = np.linspace(0, h_img - 1, ph).round().astype(int)
        xs_pq = np.linspace(0, w_img - 1, pw).round().astype(int)
        yy_pq, xx_pq = np.meshgrid(ys_pq, xs_pq, indexing="ij")

        v_sub = valid[yy_pq, xx_pq]
        u_flat = xx_pq[v_sub]
        v_flat = yy_pq[v_sub]
        pts_flat = points[v_flat, u_flat]
        dep_flat = depth[v_flat, u_flat]
        rgb_flat = orig_rgb[v_flat, u_flat]

        if normal is not None:
            n_flat = normal[v_flat, u_flat]
            # Tilt relative to vertical gravity axis (OpenCV +Y is down, so |ny| ~ 1 is horizontal floor/ceiling!)
            horiz_cos = np.clip(np.abs(n_flat[:, 1]), 0.0, 1.0)
            tilt_deg = np.degrees(np.arccos(horiz_cos)).astype(np.float32)
            nx_col, ny_col, nz_col = n_flat[:, 0], n_flat[:, 1], n_flat[:, 2]
        else:
            zeros_f = np.zeros(len(u_flat), dtype=np.float32)
            nx_col, ny_col, nz_col, tilt_deg = zeros_f, zeros_f, zeros_f, zeros_f

        pq_df = pl.DataFrame(
            {
                "u_px": u_flat.astype(np.int64),
                "v_px": v_flat.astype(np.int64),
                "x_m": np.round(pts_flat[:, 0].astype(np.float64), 4),
                "y_m": np.round(pts_flat[:, 1].astype(np.float64), 4),
                "z_depth_m": np.round(dep_flat.astype(np.float64), 4),
                "normal_x": np.round(nx_col.astype(np.float64), 4),
                "normal_y": np.round(ny_col.astype(np.float64), 4),
                "normal_z": np.round(nz_col.astype(np.float64), 4),
                "surface_tilt_deg": np.round(tilt_deg.astype(np.float64), 2),
                "r": rgb_flat[:, 0].astype(np.int64),
                "g": rgb_flat[:, 1].astype(np.int64),
                "b": rgb_flat[:, 2].astype(np.int64),
            }
        )
        pq_buf = io.BytesIO()
        pq_df.write_parquet(pq_buf)
        pq_uri = store.upload_bytes(
            pq_buf.getvalue(),
            f"{prefix}/points_3d.parquet",
            content_type="application/octet-stream",
        )

        # Build compact aspect-preserving UI 3D measurement grid (up to 96x72) for instant browser click-to-measure
        g_scale = min(1.0, UI_GRID_MAX_SIDE / float(max(w_img, h_img)))
        gw = max(24, int(round(w_img * g_scale)))
        gh = max(24, int(round(h_img * g_scale)))
        ys_ui = np.linspace(0, h_img - 1, gh).round().astype(int)
        xs_ui = np.linspace(0, w_img - 1, gw).round().astype(int)

        points_grid: list[list[list[float] | None]] = []
        normals_grid: list[list[list[float] | None]] = []
        for yi in ys_ui:
            p_row: list[list[float] | None] = []
            n_row: list[list[float] | None] = []
            for xi in xs_ui:
                if valid[yi, xi]:
                    px, py, pz = points[yi, xi]
                    p_row.append([round(float(px), 4), round(float(py), 4), round(float(pz), 4)])
                    if normal is not None:
                        nx, ny, nz = normal[yi, xi]
                        n_row.append([round(float(nx), 4), round(float(ny), 4), round(float(nz), 4)])
                    else:
                        n_row.append(None)
                else:
                    p_row.append(None)
                    n_row.append(None)
            points_grid.append(p_row)
            normals_grid.append(n_row)

        # 20-bin metric depth histogram (in meters)
        hist_max = max(depth_p95_m * 1.05, depth_min_m + 0.1)
        counts, edges = np.histogram(np.clip(valid_depths, depth_min_m, hist_max), bins=20, range=(depth_min_m, hist_max))
        depth_histogram = [
            {
                "bin_start_m": round(float(edges[i]), 2),
                "bin_end_m": round(float(edges[i + 1]), 2),
                "pct_pixels": round((float(counts[i]) / max(1, valid_count)) * 100.0, 2),
            }
            for i in range(len(counts))
        ]

        # Surface orientation breakdown from pure MoGe-2 normals
        orientation_breakdown: dict[str, float] = {}
        if normal is not None and len(tilt_deg) > 0:
            horiz_pct = round(float((tilt_deg <= 25.0).mean() * 100.0), 1)
            vert_pct = round(float((tilt_deg >= 65.0).mean() * 100.0), 1)
            sloped_pct = round(max(0.0, 100.0 - horiz_pct - vert_pct), 1)
            orientation_breakdown = {
                "horizontal_pct": horiz_pct,
                "vertical_pct": vert_pct,
                "sloped_pct": sloped_pct,
            }

        model_label = f"Microsoft MoGe-2 ({repo_id.split('/')[-1]})"

        canvas_uri = store.put_json(
            {
                "chart_type": "geometry_3d",
                "model_used": model_label,
                "fov_x_deg": fov_x_deg,
                "fov_y_deg": fov_y_deg,
                "intrinsics": [[round(float(v), 5) for v in row] for row in intrinsics],
                "depth_min_m": depth_min_m,
                "depth_median_m": depth_median_m,
                "depth_p95_m": depth_p95_m,
                "depth_max_m": depth_max_m,
                "valid_mask_pct": valid_mask_pct,
                "image_width": w_img,
                "image_height": h_img,
                "grid_width": gw,
                "grid_height": gh,
                "source_image_uri": src_uri,
                "depth_png_uri": depth_uri,
                "normal_png_uri": normal_uri,
                "points_parquet_uri": pq_uri,
                "points_grid": points_grid,
                "normals_grid": normals_grid,
                "depth_histogram": depth_histogram,
                "orientation_breakdown": orientation_breakdown,
                "measurements": [m.model_dump() for m in measurements],
            },
            f"{prefix}/canvas.json",
        )

        summary = Geometry3DSummary(
            model_used=model_label,
            fov_x_deg=fov_x_deg,
            fov_y_deg=fov_y_deg,
            depth_min_m=depth_min_m,
            depth_median_m=depth_median_m,
            depth_max_m=depth_max_m,
            valid_mask_pct=valid_mask_pct,
            points_parquet_uri=pq_uri,
            source_image_uri=src_uri,
            depth_png_uri=depth_uri,
            normal_png_uri=normal_uri,
            measurements=measurements,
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
