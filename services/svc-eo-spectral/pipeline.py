from __future__ import annotations

import importlib.util
import inspect
import io
import json
from pathlib import Path
import sys
import time
from typing import Any

from huggingface_hub import hf_hub_download
import numpy as np
from PIL import Image
import polars as pl
import tifffile
import torch
import torch.nn.functional as F

from rampage_contracts import (
    ArtifactStore,
    EoSpectralSummary,
    PredictRequest,
    PredictResponse,
    SpectralBandShift,
    ValidateRequest,
    ValidateResponse,
    ValidationIssue,
)

SUPPORTED_EXTENSIONS = {".tif", ".tiff", ".npz", ".npy"}
PRITHVI_REPO_ID = "ibm-nasa-geospatial/Prithvi-EO-2.0-300M"
PRITHVI_WEIGHTS_FILE = "Prithvi_EO_V2_300M.pt"

HLS_BAND_SPECS: list[tuple[str, str, int]] = [
    ("B02", "Blue (B02)", 490),
    ("B03", "Green (B03)", 560),
    ("B04", "Red (B04)", 665),
    ("B8A", "Narrow NIR (B8A)", 865),
    ("B11", "SWIR 1 (B11)", 1610),
    ("B12", "SWIR 2 (B12)", 2190),
]

DEFAULT_HLS_MEAN = [1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0]
DEFAULT_HLS_STD = [2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0]
UI_GRID_RES = 56

_ENGINE_CACHE: dict[str, dict[str, Any]] = {}


def _ext_from_uri(uri: str) -> str:
    return Path(uri.split("?", 1)[0]).suffix.lower()


def _turbo_colormap_u8(norm_01: np.ndarray) -> np.ndarray:
    """Vectorized Google Turbo perceptual colormap (returns uint8 HxWx3 RGB without OpenCV dependency)."""
    x = np.clip(norm_01, 0.0, 1.0).astype(np.float32)
    r = np.clip(0.13572 + x * (4.61539 + x * (-42.6603 + x * (132.131 + x * (-152.942 + x * 59.286)))), 0.0, 1.0)
    g = np.clip(0.09140 + x * (2.19418 + x * (4.84296 + x * (-14.1850 + x * (4.27729 + x * 2.82956)))), 0.0, 1.0)
    b = np.clip(0.10667 + x * (12.6419 + x * (-60.5820 + x * (110.362 + x * (-89.9031 + x * 27.3482)))), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).round().astype(np.uint8)


def _decode_multispectral_cube(raw: bytes, ext: str) -> tuple[np.ndarray, list[str]]:
    """
    Decodes a 16-bit/float32 multispectral tensor into canonical HLS shape (6, T, H, W) in 0..10000 reflectance units.
    Supports:
      - (T, 6, H, W) or (6, T, H, W) 4D GeoTIFF / TIFF / NPZ / NPY
      - (6, H, W) or (H, W, 6) single-date 6-band GeoTIFF / TIFF
      - (6*T, H, W) or (H, W, 6*T) stacked multi-date 6-band GeoTIFF / TIFF (T in 1..4)
    """
    warnings: list[str] = []
    if ext in {".tif", ".tiff"}:
        arr = tifffile.imread(io.BytesIO(raw))
    elif ext == ".npz":
        npz = np.load(io.BytesIO(raw))
        key = next(iter(npz.files))
        arr = npz[key]
    elif ext == ".npy":
        arr = np.load(io.BytesIO(raw))
    else:
        raise ValueError(f"Unsupported extension '{ext}'. Expected .tif, .tiff, .npz, or .npy.")

    arr = np.asarray(arr, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=10000.0, neginf=0.0)

    if arr.ndim == 4:
        if arr.shape[1] == 6:
            # (T, 6, H, W) -> (6, T, H, W)
            cthw = np.transpose(arr, (1, 0, 2, 3))
        elif arr.shape[0] == 6:
            # Already (6, T, H, W)
            cthw = arr
        elif arr.shape[-1] == 6:
            # (T, H, W, 6) -> (6, T, H, W)
            cthw = np.transpose(arr, (3, 0, 1, 2))
        else:
            raise ValueError(f"4D tensor shape {arr.shape} must have a 6-band HLS axis (Blue..SWIR2).")
    elif arr.ndim == 3:
        if arr.shape[0] == 6:
            cthw = arr[:, None, :, :]
        elif arr.shape[-1] == 6:
            cthw = np.transpose(arr, (2, 0, 1))[:, None, :, :]
        elif arr.shape[0] % 6 == 0 and (arr.shape[0] // 6) <= 8:
            t_dim = arr.shape[0] // 6
            cthw = np.transpose(arr.reshape(t_dim, 6, arr.shape[1], arr.shape[2]), (1, 0, 2, 3))
        elif arr.shape[-1] % 6 == 0 and (arr.shape[-1] // 6) <= 8:
            t_dim = arr.shape[-1] // 6
            hw_ct = np.transpose(arr, (2, 0, 1)).reshape(t_dim, 6, arr.shape[0], arr.shape[1])
            cthw = np.transpose(hw_ct, (1, 0, 2, 3))
        else:
            raise ValueError(
                f"3D tensor shape {arr.shape} does not contain 6 HLS bands (B02, B03, B04, B8A, B11, B12). "
                "Upload a 6-band (or 6*T multi-temporal) 16-bit GeoTIFF/NPZ."
            )
    else:
        raise ValueError(f"Expected 3D or 4D multispectral tensor, got shape {arr.shape}.")

    if cthw.shape[1] > 4:
        warnings.append(f"Truncated {cthw.shape[1]} temporal passes to the latest 4 passes for Prithvi-EO-2.0.")
        cthw = cthw[:, -4:, :, :]

    # Official IBM/NASA HLS unit convention: if surface reflectance is float [0..1], scale by 10,000
    positive_vals = cthw[cthw > 0]
    if positive_vals.size > 0 and float(np.percentile(positive_vals, 99.0)) <= 2.0:
        cthw = cthw * 10000.0
        warnings.append("Scaled [0..1] float surface reflectance by 10,000 to match NASA HLS uint16 units.")

    return cthw.astype(np.float32), warnings


def _load_prithvi_eo2_engine(device: str) -> dict[str, Any]:
    if device in _ENGINE_CACHE:
        return _ENGINE_CACHE[device]

    cfg_path = hf_hub_download(repo_id=PRITHVI_REPO_ID, filename="config.json")
    mae_py_path = hf_hub_download(repo_id=PRITHVI_REPO_ID, filename="prithvi_mae.py")
    ckpt_path = hf_hub_download(repo_id=PRITHVI_REPO_ID, filename=PRITHVI_WEIGHTS_FILE)

    # Fix upstream CPU-only torch.from_numpy(new_pos_embed) inside interpolate_pos_encoding so T!=4 works natively on CUDA
    src_code = Path(mae_py_path).read_text()
    patched_code = src_code.replace(
        "new_pos_embed = torch.from_numpy(new_pos_embed).float().unsqueeze(0)",
        "new_pos_embed = torch.from_numpy(new_pos_embed).to(device=pos_embed.device, dtype=pos_embed.dtype).unsqueeze(0)",
    )
    local_mod_path = Path(__file__).resolve().parent / "_prithvi_mae_runtime.py"
    local_mod_path.write_text(patched_code)

    spec = importlib.util.spec_from_file_location("_prithvi_mae_runtime", str(local_mod_path))
    assert spec is not None and spec.loader is not None
    prithvi_mod = importlib.util.module_from_spec(spec)
    sys.modules["_prithvi_mae_runtime"] = prithvi_mod
    spec.loader.exec_module(prithvi_mod)
    PrithviMAE = prithvi_mod.PrithviMAE

    cfg_raw = json.loads(Path(cfg_path).read_text())
    pc = cfg_raw.get("pretrained_cfg", cfg_raw)
    mean = np.asarray(pc.get("mean", DEFAULT_HLS_MEAN), dtype=np.float32)
    std = np.asarray(pc.get("std", DEFAULT_HLS_STD), dtype=np.float32)
    img_size = int(pc.get("img_size", 224))

    init_params = set(inspect.signature(PrithviMAE.__init__).parameters.keys()) - {"self"}
    model_kwargs = {k: v for k, v in pc.items() if k in init_params}
    model = PrithviMAE(**model_kwargs)

    try:
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except TypeError:
        state_dict = torch.load(ckpt_path, map_location="cpu")

    for k in list(state_dict.keys()):
        if "pos_embed" in k:
            del state_dict[k]
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()

    engine = {
        "model": model,
        "mean": mean,
        "std": std,
        "img_size": img_size,
        "device": device,
    }
    _ENGINE_CACHE[device] = engine
    return engine


def _forward_prithvi_with_fixed_noise(
    model: Any,
    x_norm: torch.Tensor,
    mask_ratio: float,
    fixed_noise: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Executes PrithviMAE with a deterministic token mask via `fixed_noise` (small=keep, large=masked),
    returning unpatchified `(pred_cube, mask_cube)` of shape `(B, 6, T, img_size, img_size)`.
    """
    orig_rm = model.encoder.random_masking

    def _deterministic_rm(sequence: torch.Tensor, mr: float, noise: torch.Tensor | None = None):
        n_use = fixed_noise.to(device=sequence.device, dtype=sequence.dtype)
        if n_use.shape[0] != sequence.shape[0]:
            n_use = n_use.expand(sequence.shape[0], -1)
        return orig_rm(sequence, mr, noise=n_use)

    model.encoder.random_masking = _deterministic_rm
    try:
        fwd_sig = inspect.signature(model.forward)
        with torch.no_grad():
            if "mask_ratio" in fwd_sig.parameters:
                out = model(x_norm, mask_ratio=mask_ratio)
            else:
                out = model(x_norm, None, None, mask_ratio)
    finally:
        model.encoder.random_masking = orig_rm

    # PrithviMAE.forward returns (loss, pred, mask) or (latent, pred, mask)
    _, pred_tokens, mask_tokens = out
    pred_img = model.unpatchify(pred_tokens)
    mask_img = model.unpatchify(mask_tokens.unsqueeze(-1).repeat(1, 1, pred_tokens.shape[-1]))
    return pred_img, mask_img


def _reconstruct_target_pass_tiled(
    engine: dict[str, Any],
    cthw_refl: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, str]:
    """
    Runs pure Prithvi-EO-2.0-300M across arbitrary (6, T, H, W) spatial dimensions using 224x224 tiling:
      - T >= 2: 100% counterfactual prediction of latest pass t_{T-1} from unmasked historical passes t_0..t_{T-2}.
      - T == 1: 4-fold complementary out-of-mask spatial reconstruction (mask_ratio=0.75).
    Returns `(pred_target_refl_6xHxW, divergence_sigma_HxW, inference_mode_label)`.
    """
    model = engine["model"]
    mean = engine["mean"][:, None, None, None]  # (6, 1, 1, 1)
    std = engine["std"][:, None, None, None]
    win = int(engine["img_size"])               # 224
    device = engine["device"]

    c_dim, t_dim, orig_h, orig_w = cthw_refl.shape
    norm_cube = (cthw_refl - mean) / std        # (6, T, H, W)

    # If frame is smaller than 224x224, bilinearly upsample to 224x224 and project back after inference
    work_t = torch.from_numpy(norm_cube)
    resized_small = False
    if orig_h < win or orig_w < win:
        resized_small = True
        new_h, new_w = max(win, orig_h), max(win, orig_w)
        work_t = F.interpolate(
            work_t.reshape(c_dim * t_dim, orig_h, orig_w).unsqueeze(0),
            size=(new_h, new_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).reshape(c_dim, t_dim, new_h, new_w)

    _, _, work_h, work_w = work_t.shape
    pad_h = (win - (work_h % win)) % win
    pad_w = (win - (work_w % win)) % win
    if pad_h > 0 or pad_w > 0:
        work_4d = work_t.reshape(c_dim * t_dim, work_h, work_w).unsqueeze(0)
        work_4d = F.pad(work_4d, (0, pad_w, 0, pad_h), mode="reflect")
        padded_t = work_4d.squeeze(0).reshape(c_dim, t_dim, work_h + pad_h, work_w + pad_w)
    else:
        padded_t = work_t

    _, _, H_pad, W_pad = padded_t.shape
    tiles: list[torch.Tensor] = []
    coords: list[tuple[int, int]] = []
    for y0 in range(0, H_pad, win):
        for x0 in range(0, W_pad, win):
            tiles.append(padded_t[:, :, y0 : y0 + win, x0 : x0 + win])
            coords.append((y0, x0))

    batch_x = torch.stack(tiles, dim=0).to(device=device, dtype=torch.float32)  # (B_tiles, 6, T, 224, 224)
    p_per_frame = (win // 16) * (win // 16)  # 196 tokens per frame
    total_tokens = t_dim * p_per_frame

    if t_dim >= 2:
        # Mask 100% of final timestamp t_{T-1}; keep 100% of historical timestamps t_0..t_{T-2}
        mask_ratio = 1.0 / float(t_dim)
        noise = torch.zeros((1, total_tokens), dtype=torch.float32, device=device)
        noise[:, (t_dim - 1) * p_per_frame :] = 1.0
        # Add tiny tie-breaking ramp strictly within [0..0.01] and [1.0..1.01] so argsort is 100% deterministic
        noise = noise + torch.linspace(0.0, 0.001, total_tokens, device=device).unsqueeze(0)

        pred_batch, _ = _forward_prithvi_with_fixed_noise(model, batch_x, mask_ratio=mask_ratio, fixed_noise=noise)
        pred_last_norm = pred_batch[:, :, -1, :, :].detach().cpu()  # (B_tiles, 6, 224, 224)
        mode_label = f"{t_dim}-Pass Spatiotemporal Counterfactual (t1..t{t_dim - 1} → t{t_dim})"
    else:
        # Single-timestamp 6-band cube: 4-fold complementary spatial masking (mask_ratio = 0.75)
        mask_ratio = 0.75
        stitched_tiles = torch.zeros((batch_x.shape[0], c_dim, win, win), dtype=torch.float32)
        weight_tiles = torch.zeros((batch_x.shape[0], c_dim, win, win), dtype=torch.float32)

        idx_arange = torch.arange(total_tokens, device=device)
        for fold in range(4):
            # Keep tokens where (idx % 4 == fold) -> noise=0.0; mask the remaining 75% -> noise=1.0
            is_masked = (idx_arange % 4 != fold).float()
            noise = is_masked.unsqueeze(0) + torch.linspace(0.0, 0.001, total_tokens, device=device).unsqueeze(0)
            pred_f, mask_f = _forward_prithvi_with_fixed_noise(model, batch_x, mask_ratio=mask_ratio, fixed_noise=noise)
            p_cpu = pred_f[:, :, 0, :, :].detach().cpu()
            m_cpu = (mask_f[:, :, 0, :, :].detach().cpu() > 0.5).float()
            stitched_tiles += p_cpu * m_cpu
            weight_tiles += m_cpu

        pred_last_norm = stitched_tiles / torch.clamp(weight_tiles, min=1.0)
        mode_label = "Single-Pass 4-Fold Complementary Spatial MAE (75% Masking)"

    # Reassemble tiles into full padded frame, crop padding, and resize back if upsampled
    pred_canvas = torch.zeros((c_dim, H_pad, W_pad), dtype=torch.float32)
    for idx_t, (y0, x0) in enumerate(coords):
        pred_canvas[:, y0 : y0 + win, x0 : x0 + win] = pred_last_norm[idx_t]

    pred_cropped = pred_canvas[:, :work_h, :work_w]
    if resized_small:
        pred_cropped = F.interpolate(
            pred_cropped.unsqueeze(0),
            size=(orig_h, orig_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

    pred_last_norm_np = pred_cropped.numpy()                       # (6, H, W) in Prithvi normalized space
    obs_last_norm_np = norm_cube[:, -1, :, :]                      # (6, H, W) in Prithvi normalized space

    # Pure Prithvi 6-Band RMS Standardized Spectral Divergence (in model sigma units)
    diff_norm = obs_last_norm_np - pred_last_norm_np               # (6, H, W)
    divergence_map = np.sqrt(np.mean(diff_norm ** 2, axis=0)).astype(np.float32)

    pred_target_refl = np.clip(
        pred_last_norm_np * engine["std"][:, None, None] + engine["mean"][:, None, None],
        0.0,
        10000.0,
    ).astype(np.float32)
    return pred_target_refl, divergence_map, mode_label


def _composite_to_png_bytes(
    refl_6xhxw: np.ndarray,
    band_indices: tuple[int, int, int],
    ref_stretch_cube: np.ndarray | None = None,
) -> bytes:
    """Renders 16-bit reflectance bands into an 8-bit display PNG using consistent 1st-99th percentile stretch."""
    ref = ref_stretch_cube if ref_stretch_cube is not None else refl_6xhxw
    chans: list[np.ndarray] = []
    for b_idx in band_indices:
        plane = refl_6xhxw[b_idx]
        ref_plane = ref[b_idx]
        lo = float(np.percentile(ref_plane, 1.0))
        hi = max(lo + 250.0, float(np.percentile(ref_plane, 99.0)))
        stretched = np.clip((plane - lo) / (hi - lo), 0.0, 1.0)
        # Gentle gamma 0.85 for linear surface reflectance visibility
        chans.append(((stretched ** 0.85) * 255.0).round().astype(np.uint8))

    rgb = np.stack(chans, axis=-1)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def validate_eo_input(store: ArtifactStore, req: ValidateRequest) -> ValidateResponse:
    ext = _ext_from_uri(req.input_uri)
    if ext not in SUPPORTED_EXTENSIONS:
        return ValidateResponse(
            valid=False,
            issues=[
                ValidationIssue(
                    severity="error",
                    code="UNSUPPORTED_EO_FORMAT",
                    message=f"Extension '{ext}' is not supported. Expected one of {sorted(SUPPORTED_EXTENSIONS)}.",
                )
            ],
        )

    try:
        raw = store.download_bytes(req.input_uri)
        cthw, warnings = _decode_multispectral_cube(raw, ext)
    except Exception as exc:
        return ValidateResponse(
            valid=False,
            issues=[ValidationIssue(severity="error", code="EO_TENSOR_DECODE_ERROR", message=str(exc))],
        )

    c_dim, t_dim, h_img, w_img = cthw.shape
    issues = [ValidationIssue(severity="warning", code="EO_NOTE", message=w) for w in warnings]
    return ValidateResponse(
        valid=True,
        inferred_schema={
            "bands": f"{c_dim} HLS (B02..B12)",
            "timestamps": str(t_dim),
            "height": str(h_img),
            "width": str(w_img),
        },
        row_count=t_dim,
        issues=issues,
    )


def run_eo_spectral_analysis(store: ArtifactStore, req: PredictRequest) -> PredictResponse:
    t0 = time.perf_counter()
    try:
        ext = _ext_from_uri(req.input_uri)
        raw = store.download_bytes(req.input_uri)
        cthw_refl, warnings = _decode_multispectral_cube(raw, ext)
        c_dim, t_dim, h_img, w_img = cthw_refl.shape

        spatial_res_m = float(
            req.parameters.get("spatial_resolution_m")
            if req.parameters.get("spatial_resolution_m") is not None
            else 30.0
        )
        div_threshold = float(
            req.parameters.get("divergence_threshold")
            if req.parameters.get("divergence_threshold") is not None
            else 0.65
        )

        device = "cpu" if req.hardware_bracket == "cpu" or not torch.cuda.is_available() else "cuda"
        engine = _load_prithvi_eo2_engine(device)

        pred_refl, div_map, mode_label = _reconstruct_target_pass_tiled(engine, cthw_refl)
        obs_refl = cthw_refl[:, -1, :, :]  # Latest 6-band acquisition (6, H, W)
        std_vec = engine["std"]

        # Area metrics (at 30m HLS resolution, 1 pixel = 900 m² = 0.09 hectares)
        px_area_ha = (spatial_res_m * spatial_res_m) / 10_000.0
        changed_mask = div_map >= div_threshold
        changed_px_count = int(changed_mask.sum())
        total_px = max(1, h_img * w_img)
        changed_area_pct = round((changed_px_count / float(total_px)) * 100.0, 2)
        changed_area_ha = round(changed_px_count * px_area_ha, 2)
        peak_div_sigma = round(float(div_map.max()), 4)

        # Evaluate per-band Prithvi divergence attribution inside hotspot (or top 5% pixels if none >= cutoff)
        hotspot_mask = changed_mask if changed_px_count >= 16 else (div_map >= np.percentile(div_map, 95.0))
        band_shifts: list[SpectralBandShift] = []
        for b_idx, (b_code, b_name, wl_nm) in enumerate(HLS_BAND_SPECS):
            b_div = np.abs(obs_refl[b_idx] - pred_refl[b_idx]) / float(std_vec[b_idx])
            band_shifts.append(
                SpectralBandShift(
                    band_code=b_code,
                    band_name=b_name,
                    wavelength_nm=wl_nm,
                    mean_divergence_sigma=round(float(b_div[hotspot_mask].mean()), 4),
                    hotspot_observed_refl=round(float(obs_refl[b_idx][hotspot_mask].mean()), 1),
                    hotspot_predicted_refl=round(float(pred_refl[b_idx][hotspot_mask].mean()), 1),
                )
            )

        dominant_band = max(band_shifts, key=lambda b: b.mean_divergence_sigma).band_name

        # Render 3 multi-band PNG visual composites + continuous Turbo divergence map
        true_rgb_png = _composite_to_png_bytes(obs_refl, (2, 1, 0))
        swir_false_png = _composite_to_png_bytes(obs_refl, (5, 3, 2))
        counterfactual_rgb_png = _composite_to_png_bytes(pred_refl, (2, 1, 0), ref_stretch_cube=obs_refl)

        div_max_vis = max(float(np.percentile(div_map, 99.5)), 0.5)
        turbo_u8 = _turbo_colormap_u8(div_map / div_max_vis)
        div_buf = io.BytesIO()
        Image.fromarray(turbo_u8, mode="RGB").save(div_buf, format="PNG")

        prefix = req.output_prefix.strip("/")
        true_uri = store.upload_bytes(true_rgb_png, f"{prefix}/true_color_rgb.png", content_type="image/png")
        swir_uri = store.upload_bytes(swir_false_png, f"{prefix}/false_color_swir.png", content_type="image/png")
        cf_uri = store.upload_bytes(counterfactual_rgb_png, f"{prefix}/counterfactual_rgb.png", content_type="image/png")
        div_png_uri = store.upload_bytes(div_buf.getvalue(), f"{prefix}/divergence_turbo.png", content_type="image/png")

        # Build 8x8 pixel geospatial patch table -> eo_patches.parquet for DuckDB SQL analytics!
        cell = max(4, min(8, min(h_img, w_img) // 16))
        rows_out: list[dict[str, Any]] = []
        patch_id = 1
        eps = 1e-4

        for r_idx, y0 in enumerate(range(0, h_img, cell)):
            y1 = min(h_img, y0 + cell)
            for c_idx, x0 in enumerate(range(0, w_img, cell)):
                x1 = min(w_img, x0 + cell)
                n_px = (y1 - y0) * (x1 - x0)
                obs_sub = obs_refl[:, y0:y1, x0:x1].mean(axis=(1, 2))
                pred_sub = pred_refl[:, y0:y1, x0:x1].mean(axis=(1, 2))
                div_sub = float(div_map[y0:y1, x0:x1].mean())
                div_peak_sub = float(div_map[y0:y1, x0:x1].max())

                b_blue, b_green, b_red, b_nir, b_swir1, b_swir2 = [float(v) for v in obs_sub]
                p_red, p_nir, p_swir2 = float(pred_sub[2]), float(pred_sub[3]), float(pred_sub[5])

                ndvi = (b_nir - b_red) / max(b_nir + b_red, eps)
                pred_ndvi = (p_nir - p_red) / max(p_nir + p_red, eps)
                nbr = (b_nir - b_swir2) / max(b_nir + b_swir2, eps)
                pred_nbr = (p_nir - p_swir2) / max(p_nir + p_swir2, eps)
                ndwi = (b_green - b_nir) / max(b_green + b_nir, eps)

                rows_out.append(
                    {
                        "patch_id": patch_id,
                        "row_idx": r_idx,
                        "col_idx": c_idx,
                        "x_px": int((x0 + x1) // 2),
                        "y_px": int((y0 + y1) // 2),
                        "area_ha": round(n_px * px_area_ha, 4),
                        "prithvi_divergence": round(div_sub, 4),
                        "peak_divergence": round(div_peak_sub, 4),
                        "is_changed": bool(div_sub >= div_threshold),
                        "blue_b02": round(b_blue, 1),
                        "green_b03": round(b_green, 1),
                        "red_b04": round(b_red, 1),
                        "nir_b8a": round(b_nir, 1),
                        "swir1_b11": round(b_swir1, 1),
                        "swir2_b12": round(b_swir2, 1),
                        "pred_nir_b8a": round(p_nir, 1),
                        "pred_swir2_b12": round(p_swir2, 1),
                        "ndvi": round(ndvi, 4),
                        "pred_ndvi": round(pred_ndvi, 4),
                        "nbr": round(nbr, 4),
                        "pred_nbr": round(pred_nbr, 4),
                        "delta_nbr": round(pred_nbr - nbr, 4),
                        "ndwi": round(ndwi, 4),
                    }
                )
                patch_id += 1

        pq_df = pl.DataFrame(rows_out)
        pq_buf = io.BytesIO()
        pq_df.write_parquet(pq_buf)
        pq_uri = store.upload_bytes(
            pq_buf.getvalue(),
            f"{prefix}/eo_patches.parquet",
            content_type="application/octet-stream",
        )

        # Compact 56x56 continuous divergence_grid for 60fps browser re-thresholding & hectare calculation
        div_grid_t = F.interpolate(
            torch.from_numpy(div_map)[None, None, :, :],
            size=(UI_GRID_RES, UI_GRID_RES),
            mode="bilinear",
            align_corners=False,
        ).squeeze().numpy()
        divergence_grid = [[round(float(v), 4) for v in row] for row in div_grid_t]

        model_label = "NASA/IBM Prithvi-EO-2.0-300M (6-Band 16-Bit ViT-L)"
        total_scene_ha = round(total_px * px_area_ha, 2)

        canvas_uri = store.put_json(
            {
                "chart_type": "eo_spectral",
                "model_used": model_label,
                "inference_mode": mode_label,
                "num_bands": c_dim,
                "num_timestamps": t_dim,
                "image_width": w_img,
                "image_height": h_img,
                "spatial_resolution_m": spatial_res_m,
                "total_scene_ha": total_scene_ha,
                "divergence_threshold": div_threshold,
                "peak_divergence_sigma": peak_div_sigma,
                "changed_area_pct": changed_area_pct,
                "changed_area_ha": changed_area_ha,
                "dominant_divergent_band": dominant_band,
                "true_color_png_uri": true_uri,
                "false_color_swir_png_uri": swir_uri,
                "counterfactual_rgb_png_uri": cf_uri,
                "divergence_png_uri": div_png_uri,
                "patches_parquet_uri": pq_uri,
                "divergence_grid": divergence_grid,
                "band_shifts": [b.model_dump() for b in band_shifts],
            },
            f"{prefix}/canvas.json",
        )

        summary = EoSpectralSummary(
            model_used=model_label,
            inference_mode=mode_label,
            num_bands=c_dim,
            num_timestamps=t_dim,
            image_width=w_img,
            image_height=h_img,
            spatial_resolution_m=spatial_res_m,
            divergence_threshold=div_threshold,
            peak_divergence_sigma=peak_div_sigma,
            changed_area_pct=changed_area_pct,
            changed_area_ha=changed_area_ha,
            dominant_divergent_band=dominant_band,
            patches_parquet_uri=pq_uri,
            true_color_png_uri=true_uri,
            false_color_swir_png_uri=swir_uri,
            counterfactual_rgb_png_uri=cf_uri,
            band_shifts=band_shifts,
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
