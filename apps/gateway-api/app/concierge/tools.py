from __future__ import annotations
from rampage_contracts.tenancy import GpuQuotaExceededError, TenantAccessDeniedError, verify_s3_uri_access
from app.tenancy import consume_gpu_quota_for_service, validate_tenant_sql_query
from pathlib import Path

from datetime import date, datetime
import io
import math
import uuid
from typing import Any, Literal

import httpx
import numpy as np
import polars as pl
from pydantic import BaseModel, Field

from app.config import RegisteredService
from rampage_contracts import (
    ArtifactStore,
    CapabilitySpec,
    HardwareBracket,
    PredictRequest,
    PredictResponse,
    ValidateRequest,
    ValidateResponse,
)

SemanticRole = Literal[
    "identifier",
    "series_id",
    "timestamp",
    "binary_flag",
    "categorical",
    "numeric",
    "text",
    "constant",
]

ID_TOKENS = {"id", "uuid", "guid", "row_id", "index", "email", "phone"}
SERIES_ID_TOKENS = {"sku", "item_id", "series_id", "unique_id", "store_id", "product_id", "sensor_id"}
TEMPORAL_TOKENS = {"date", "timestamp", "ds", "datetime", "time", "observed_at"}
TABULAR_TARGET_TOKENS = {"target", "label", "churn", "y", "fraud", "default", "converted", "outcome", "class"}
STRICT_TABULAR_TARGET_TOKENS = {"label", "churn", "fraud", "default", "converted", "outcome", "class"}
FORECAST_TARGET_TOKENS = {"demand", "sales", "revenue", "value", "count", "quantity", "volume", "load", "y", "target"}


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    null_count: int
    null_pct: float = 0.0
    n_unique: int
    unlabeled_tail_rows: int = 0
    semantic_role: SemanticRole = "numeric"
    summary_stats: dict[str, Any] = Field(default_factory=dict)


class TargetCandidate(BaseModel):
    column: str
    inferred_task: Literal["forecasting", "binary", "multiclass", "regression"]
    confidence: Literal["high", "medium"]
    unlabeled_tail_rows: int = 0
    reason: str


class DatasetProfile(BaseModel):
    artifact_uri: str
    row_count: int
    column_count: int
    columns: list[ColumnProfile]
    sample_rows: list[dict[str, Any]]
    tail_sample_rows: list[dict[str, Any]] = Field(default_factory=list)
    suggested_domain: str
    candidate_targets: list[TargetCandidate] = Field(default_factory=list)
    hygiene_warnings: list[str] = Field(default_factory=list)


def _json_clean_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for row in rows:
        item: dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(v, (datetime, date)):
                item[k] = v.isoformat()
            elif isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                item[k] = None
            else:
                item[k] = v
        cleaned.append(item)
    return cleaned


def _compute_trailing_nulls(s: pl.Series, row_count: int, null_count: int) -> int:
    if null_count == 0 or row_count == 0:
        return 0
    if null_count == row_count:
        return row_count
    return int(s.is_not_null().reverse().cast(pl.Int8).arg_max())


def _is_regular_time_axis(df: pl.DataFrame, col_name: str) -> bool:
    s = df[col_name]
    null_ratio = s.null_count() / max(df.height, 1)
    if null_ratio > 0.05:
        return False
    ts = s if s.dtype.is_temporal() else s.cast(pl.String).str.to_datetime(strict=False)
    uniq_ts = ts.drop_nulls().unique().sort()
    if uniq_ts.len() < 3:
        return False
    diffs = uniq_ts.to_physical().cast(pl.Int64).diff().drop_nulls()
    if diffs.len() == 0:
        return False
    vc = diffs.value_counts(sort=True)
    top_count = int(vc[vc.columns[1]][0])
    if (top_count / diffs.len()) >= 0.65:
        return True
    pos_diffs = diffs.filter(diffs > 0).cast(pl.Float64)
    if pos_diffs.len() >= 3:
        mean_d = float(pos_diffs.mean() or 0.0)
        std_d = float(pos_diffs.std() or 0.0)
        if mean_d > 0.0 and (std_d / mean_d) <= 0.12:
            return True
    return False




def _is_causal_uplift_sheet(df: pl.DataFrame) -> bool:
    """
    Detects observational or A/B promo/intervention causal uplift spreadsheets
    (binary treatment/discount/promo/intervention column + outcome column + >=2 covariates).
    """
    if df.height < 24 or len(df.columns) < 4:
        return False
    for col_name in df.columns:
        dt_str = str(df.schema[col_name]).lower()
        if "date" in dt_str or "time" in dt_str or col_name.lower() in {"date", "timestamp", "ds", "datetime"}:
            return False

    treat_kws = (
        "promo_discount_sent",
        "promo_sent",
        "discount_sent",
        "offer_sent",
        "coupon_sent",
        "campaign_sent",
        "treatment",
        "treated",
        "intervention",
    )
    out_kws = ("renewed", "converted", "retained", "purchased", "outcome", "responded", "revenue_after", "spend_after")

    t_candidates = [
        c for c in df.columns
        if any(k == c.lower() or k in c.lower() for k in treat_kws)
        and df[c].drop_nulls().n_unique() == 2
    ]
    if not t_candidates:
        return False
    y_candidates = [
        c for c in df.columns
        if c != t_candidates[0] and any(k == c.lower() or k in c.lower() for k in out_kws)
    ]
    return bool(y_candidates)


def _is_prescriptive_optimization_sheet(df: pl.DataFrame) -> bool:
    """
    Detects decision/allocation spreadsheets (unit cost + unit profit/benefit + min/max bounds or capacity)
    without ever colliding with TabICLv2 partial-null target sheets or timestamped time-series sheets.
    """
    cols_low = [c.lower() for c in df.columns]
    # Skip if any column has partial nulls (tabular scoring tail) or looks like a time-series timestamp
    for col_name in df.columns:
        nc = df[col_name].null_count()
        if 0 < nc < df.height:
            return False
        dt_str = str(df.schema[col_name]).lower()
        if "date" in dt_str or "time" in dt_str or col_name.lower() in {"date", "timestamp", "ds", "datetime"}:
            return False

    has_cost = any(any(k in c for k in ("unit_cost", "cost_usd", "cost_per_unit", "capital_req")) for c in cols_low)
    has_benefit = any(any(k in c for k in ("unit_profit", "profit_usd", "unit_margin", "net_benefit", "expected_return")) for c in cols_low)
    has_bounds = any(any(k in c for k in ("min_safety", "min_units", "max_forecast", "max_demand", "max_units", "pallet_m3", "volume_m3")) for c in cols_low)
    return bool(has_cost and has_benefit and has_bounds)


def profile_tabular_artifact(store: ArtifactStore, artifact_uri: str) -> DatasetProfile:
    """Smart Polars Semantic & Split Profiler: detects unlabeled tails, targets, leaks, and wide TS panels."""
    _code_exts = (
        ".py", ".sql", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go",
        ".java", ".cpp", ".c", ".h", ".yaml", ".yml", ".toml", ".sh",
    )
    _code_low = artifact_uri.split("?", 1)[0].lower()
    if _code_low.endswith(_code_exts):
        _c_raw = store.download_bytes(artifact_uri)
        kb = round(len(_c_raw) / 1024.0, 1)
        ext_lbl = "." + _code_low.rsplit(".", 1)[-1]
        n_lines = max(1, len(_c_raw.splitlines()))
        return DatasetProfile(
            artifact_uri=artifact_uri,
            row_count=n_lines,
            column_count=1,
            columns=[
                ColumnProfile(
                    name="source_code_file",
                    dtype=f"Source Code ({ext_lbl} · {n_lines} lines · {kb} KB)",
                    null_count=0,
                    n_unique=1,
                    semantic_role="text",
                    summary_stats={"extension": ext_lbl, "lines": n_lines, "size_kb": kb},
                )
            ],
            sample_rows=[],
            suggested_domain="coding",
            hygiene_warnings=[
                f"Source code file detected ({ext_lbl}, {n_lines} lines) — call `run_code_engineering_studio` (4-bit Qwen3-Coder-30B-A3B-Instruct + isolated AST/pytest sandbox) to debug, refactor, extend, or generate verified unit tests (`code_changes.parquet`)."
            ],
        )

    if _code_low.endswith(".zip"):
        from pathlib import Path as _CodePath
        import io as _code_io
        import zipfile as _code_zf

        try:
            _c_raw = store.download_bytes(artifact_uri)
            with _code_zf.ZipFile(_code_io.BytesIO(_c_raw), "r") as czf:
                cnames = [
                    n.lower()
                    for n in czf.namelist()
                    if not n.endswith("/") and not _CodePath(n).name.startswith((".", "__MACOSX"))
                ]
            strict_code_exts = (
                ".py", ".sql", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go",
                ".java", ".cpp", ".c", ".h", ".sh",
            )
            code_files = [n for n in cnames if n.endswith(strict_code_exts)]
            if code_files:
                kb = round(len(_c_raw) / 1024.0, 1)
                sample_list = [_CodePath(x).name for x in code_files[:6]]
                return DatasetProfile(
                    artifact_uri=artifact_uri,
                    row_count=len(cnames),
                    column_count=1,
                    columns=[
                        ColumnProfile(
                            name="code_repository_zip",
                            dtype=f"Codebase Repository ({len(cnames)} files · {len(code_files)} source files · {kb} KB)",
                            null_count=0,
                            n_unique=len(cnames),
                            semantic_role="text",
                            summary_stats={"total_files": len(cnames), "code_files": sample_list},
                        )
                    ],
                    sample_rows=[],
                    suggested_domain="coding",
                    hygiene_warnings=[
                        f"Software repository archive detected ({len(cnames)} files including {', '.join(sample_list)}) — call `run_code_engineering_studio` (4-bit Qwen3-Coder-30B-A3B-Instruct + AST/pytest sandbox) to index the repository, generate multi-file patches, and verify unit tests."
                    ],
                )
        except (TenantAccessDeniedError, GpuQuotaExceededError):
            raise
        except Exception:
            pass

    from pathlib import Path as _RagPath
    import io as _rag_io
    import zipfile as _rag_zf

    _rag_low = artifact_uri.split("?", 1)[0].lower()
    if _rag_low.endswith((".md", ".markdown", ".txt", ".rst")):
        _rag_raw = store.download_bytes(artifact_uri)
        kb = round(len(_rag_raw) / 1024.0, 1)
        ext_label = "." + _rag_low.rsplit(".", 1)[-1]
        preview_txt = _rag_raw[:240].decode("utf-8", errors="replace").replace("\n", " ").strip()
        return DatasetProfile(
            artifact_uri=artifact_uri,
            row_count=max(1, len(_rag_raw.splitlines())),
            column_count=1,
            columns=[
                ColumnProfile(
                    name="document_corpus",
                    dtype=f"Private Knowledge Document ({ext_label} · {kb} KB)",
                    null_count=0,
                    n_unique=1,
                    semantic_role="text",
                    summary_stats={"format": ext_label, "size_kb": kb, "preview": preview_txt[:120]},
                )
            ],
            sample_rows=[],
            suggested_domain="rag",
            hygiene_warnings=[
                f"Private knowledge document detected ({ext_label}, {kb} KB) — call `run_rag_knowledge_qa` (Hybrid BM25 + Qwen3-Embedding-0.6B + Qwen3-Reranker-0.6B) to answer questions with exact verbatim character-offset citations (`rag_citations.parquet`)."
            ],
        )

    if _rag_low.endswith(".zip"):
        try:
            _rag_raw = store.download_bytes(artifact_uri)
            with _rag_zf.ZipFile(_rag_io.BytesIO(_rag_raw), "r") as zarch:
                znames = [
                    n.lower()
                    for n in zarch.namelist()
                    if not n.endswith("/") and not _RagPath(n).name.startswith((".", "__MACOSX"))
                ]
            has_md_or_txt = any(n.endswith((".md", ".markdown", ".txt", ".rst")) for n in znames)
            has_csv_or_db = any(n.endswith((".csv", ".sqlite", ".db")) for n in znames)
            has_media = any(
                n.endswith(
                    (
                        ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff",
                        ".mp4", ".mov", ".avi", ".mkv", ".webm",
                        ".wav", ".flac", ".ogg", ".mp3", ".m4a",
                    )
                )
                for n in znames
            )
            if has_md_or_txt and not has_csv_or_db and not has_media:
                kb = round(len(_rag_raw) / 1024.0, 1)
                clean_files = [_RagPath(x).name for x in znames[:6]]
                return DatasetProfile(
                    artifact_uri=artifact_uri,
                    row_count=len(znames),
                    column_count=1,
                    columns=[
                        ColumnProfile(
                            name="knowledge_collection_zip",
                            dtype=f"Multi-Document Knowledge Pack ({len(znames)} files · {kb} KB)",
                            null_count=0,
                            n_unique=len(znames),
                            semantic_role="text",
                            summary_stats={"file_count": len(znames), "files": clean_files},
                        )
                    ],
                    sample_rows=[],
                    suggested_domain="rag",
                    hygiene_warnings=[
                        f"Multi-document knowledge pack detected ({len(znames)} files: {', '.join(clean_files)}) — call `run_rag_knowledge_qa` to search across all documents and transcripts with Hybrid BM25 + Qwen3-Embedding-0.6B + Qwen3-Reranker-0.6B verbatim citations."
                    ],
                )
        except (_rag_zf.BadZipFile, OSError):
            pass
    raw = store.download_bytes(artifact_uri)
    lower = artifact_uri.lower()
    rel_exts = (".zip", ".sqlite", ".db")
    if lower.endswith(rel_exts):
        import sqlite3
        import tempfile
        import zipfile

        table_profiles: list[ColumnProfile] = []
        total_rows = 0
        if lower.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(raw), mode="r") as zf:
                for member in sorted(zf.namelist()):
                    if member.endswith("/") or Path(member).name.startswith("."):
                        continue
                    m_ext = Path(member).suffix.lower()
                    if m_ext not in {".csv", ".parquet"}:
                        continue
                    m_bytes = zf.read(member)
                    df_m = pl.read_parquet(io.BytesIO(m_bytes)) if m_ext == ".parquet" else pl.read_csv(io.BytesIO(m_bytes), try_parse_dates=True)
                    total_rows += df_m.height
                    table_profiles.append(
                        ColumnProfile(
                            name=Path(member).stem,
                            dtype=f"table ({df_m.height} rows x {df_m.width} cols)",
                            null_count=0,
                            n_unique=df_m.height,
                            semantic_role="categorical",
                            summary_stats={"columns": df_m.columns[:12]},
                        )
                    )
        else:
            ext_db = "." + lower.rsplit(".", 1)[-1]
            with tempfile.NamedTemporaryFile(suffix=ext_db) as tmp:
                tmp.write(raw)
                tmp.flush()
                conn = sqlite3.connect(tmp.name)
                try:
                    t_names = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()]
                    for tn in t_names:
                        cnt = int(conn.execute(f'SELECT COUNT(*) FROM "{tn}"').fetchone()[0])
                        cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{tn}")').fetchall()]
                        total_rows += cnt
                        table_profiles.append(
                            ColumnProfile(
                                name=tn,
                                dtype=f"table ({cnt} rows x {len(cols)} cols)",
                                null_count=0,
                                n_unique=cnt,
                                semantic_role="categorical",
                                summary_stats={"columns": cols[:12]},
                            )
                        )
                finally:
                    conn.close()

        if lower.endswith(".zip") and len(table_profiles) == 0:
            ext_counts: dict[str, int] = {}
            sample_files: list[str] = []
            with zipfile.ZipFile(io.BytesIO(raw), mode="r") as zf:
                for member in sorted(zf.namelist()):
                    if member.endswith("/") or "/__MACOSX" in member or Path(member).name.startswith("."):
                        continue
                    ext_m = Path(member).suffix.lower() or ".bin"
                    ext_counts[ext_m] = ext_counts.get(ext_m, 0) + 1
                    if len(sample_files) < 8:
                        sample_files.append(Path(member).name)
            total_files = sum(ext_counts.values())
            batch_cols = [
                ColumnProfile(
                    name=f"archive_{ext_k.lstrip('.')}_items",
                    dtype=f"{cnt_v} files ({ext_k})",
                    null_count=0,
                    n_unique=cnt_v,
                    semantic_role="categorical",
                    summary_stats={"sample_files": sample_files},
                )
                for ext_k, cnt_v in sorted(ext_counts.items())
            ]
            return DatasetProfile(
                artifact_uri=artifact_uri,
                row_count=total_files,
                column_count=len(batch_cols),
                columns=batch_cols,
                sample_rows=[],
                suggested_domain="batch",
                hygiene_warnings=[
                    f"Multi-item batch archive ({total_files} files: {ext_counts}) — call `run_batch_inference` (with service_id='svc-vision-segment', 'svc-vision-anomaly', 'svc-geometry-3d', 'svc-documents', 'svc-eo-spectral', 'svc-audio', or 'svc-video-track') to pre-stage onto local NVMe and batch-score into `batch_predictions.parquet`!"
                ],
            )

        return DatasetProfile(
            artifact_uri=artifact_uri,
            row_count=total_rows,
            column_count=len(table_profiles),
            columns=table_profiles,
            sample_rows=[],
            suggested_domain="relational",
            hygiene_warnings=[
                f"Multi-table relational bundle ({len(table_profiles)} tables, {total_rows} total rows) — call `run_relational_prediction` (RelICL + TabICLv2) for zero-join foreign-key graph prediction."
            ],
        )

    video_exts = (".mp4", ".mov", ".avi", ".mkv", ".webm")
    if lower.endswith(video_exts):
        kb = round(len(raw) / 1024.0, 1)
        ext_label = "." + lower.rsplit(".", 1)[-1]
        return DatasetProfile(
            artifact_uri=artifact_uri,
            row_count=1,
            column_count=1,
            columns=[
                ColumnProfile(
                    name="video_frame_stream",
                    dtype=f"Video Clip ({ext_label} · {kb} KB)",
                    null_count=0,
                    n_unique=1,
                    semantic_role="numeric",
                    summary_stats={"format": ext_label, "size_kb": kb},
                )
            ],
            sample_rows=[],
            suggested_domain="video",
            hygiene_warnings=[
                f"Video clip detected ({ext_label}, {kb} KB) — call `run_video_tracking` (Grounding DINO + SAM 2.1 + ByteTrack) to track unique moving objects, count virtual line crossings, flag high-dwell bottlenecks, and export `video_tracks.parquet`."
            ],
        )

    audio_exts = (".wav", ".flac", ".ogg", ".mp3", ".m4a")
    if lower.endswith(audio_exts):
        import soundfile as sf

        dur_s = 0.0
        sr = 16000
        n_ch = 1
        try:
            info = sf.info(io.BytesIO(raw))
            dur_s = round(float(info.duration), 2)
            sr = int(info.samplerate)
            n_ch = int(info.channels)
        except (TenantAccessDeniedError, GpuQuotaExceededError):
            raise
        except Exception:
            dur_s = round(len(raw) / 32000.0, 2)
        kb = round(len(raw) / 1024.0, 1)
        return DatasetProfile(
            artifact_uri=artifact_uri,
            row_count=max(1, int(round(dur_s))),
            column_count=n_ch,
            columns=[
                ColumnProfile(
                    name="audio_waveform_stream",
                    dtype=f"{dur_s}s · {sr} Hz · {n_ch}ch ({kb} KB)",
                    null_count=0,
                    n_unique=1,
                    semantic_role="numeric",
                    summary_stats={"duration_s": dur_s, "sample_rate_hz": sr, "channels": n_ch, "size_kb": kb},
                )
            ],
            sample_rows=[],
            suggested_domain="audio",
            hygiene_warnings=[
                f"Audio recording detected ({dur_s}s, {sr} Hz, {n_ch} channel(s)) — call `run_audio_intelligence` (Whisper-Large-v3-Turbo + LAION CLAP) for multilingual speaker-diarized transcription, acoustic fault localization, and `audio_events.parquet` SQL search."
            ],
        )

    eo_exts = (".tif", ".tiff", ".npz", ".npy")
    if lower.endswith(eo_exts):
        import tifffile

        arr = None
        if lower.endswith((".tif", ".tiff")):
            try:
                arr = tifffile.imread(io.BytesIO(raw))
            except (TenantAccessDeniedError, GpuQuotaExceededError):
                raise
            except Exception:
                arr = None
        elif lower.endswith(".npz"):
            npz = np.load(io.BytesIO(raw))
            arr = npz[next(iter(npz.files))]
        elif lower.endswith(".npy"):
            arr = np.load(io.BytesIO(raw))

        # Route >=6-band or 4D multispectral / uint16 cubes to Prithvi-EO-2.0; let 3-channel uint8 RGB TIFFs fall through to vision
        is_multispectral = False
        if arr is not None:
            if arr.ndim == 4 or (arr.ndim == 3 and (arr.shape[0] >= 6 or arr.shape[-1] >= 6)):
                is_multispectral = True
            elif lower.endswith((".npz", ".npy")):
                is_multispectral = True

        if is_multispectral and arr is not None:
            shape_list = list(arr.shape)
            t_passes = shape_list[0] if (arr.ndim == 4 and shape_list[1] == 6) else (shape_list[1] if (arr.ndim == 4 and shape_list[0] == 6) else 1)
            band_names = ["B02_Blue", "B03_Green", "B04_Red", "B8A_Narrow_NIR", "B11_SWIR1", "B12_SWIR2"]
            band_cols = [
                ColumnProfile(
                    name=b_name,
                    dtype=f"{arr.dtype} reflectance",
                    null_count=0,
                    n_unique=100,
                    semantic_role="numeric",
                    summary_stats={"tensor_shape": shape_list},
                )
                for b_name in band_names
            ]
            return DatasetProfile(
                artifact_uri=artifact_uri,
                row_count=t_passes,
                column_count=6,
                columns=band_cols,
                sample_rows=[],
                suggested_domain="eo_spectral",
                hygiene_warnings=[
                    f"16-bit multispectral satellite tensor {shape_list} ({arr.dtype}, {t_passes} pass(es) x 6 HLS bands) — call `run_multispectral_eo_analysis` (NASA/IBM Prithvi-EO-2.0-300M)."
                ],
            )

    img_exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff")
    if lower.endswith(img_exts):
        from PIL import Image
        img = Image.open(io.BytesIO(raw))
        w, h = img.size
        kb = round(len(raw) / 1024.0, 1)
        fname = lower.rsplit("/", 1)[-1]
        is_doc_img = any(tok in fname for tok in ("invoice", "receipt", "statement", "table", "form", "scan", "doc"))
        domain = "documents" if is_doc_img else "vision"
        hint = (
            "Scanned document image detected — call `run_document_extraction` (Docling) to extract Parquet tables."
            if is_doc_img
            else "Image detected — dispatch `run_3d_geometry_reconstruction` (Microsoft MoGe-2) for 3D depth, surface normals, camera FoV & metric distance measurement in meters, `run_visual_segmentation` (Grounded SAM 2.1) for object counting & 2D pixel masks, `run_visual_anomaly_inspection` (Anomalib WinCLIP) for surface defect heatmaps, or `run_document_extraction` (Docling) for scanned tables."
        )
        return DatasetProfile(
            artifact_uri=artifact_uri,
            row_count=1,
            column_count=3,
            columns=[
                ColumnProfile(
                    name="rgb_image_frame",
                    dtype=f"{w}x{h} RGB ({kb} KB)",
                    null_count=0,
                    n_unique=1,
                    semantic_role="text",
                    summary_stats={"width": w, "height": h, "size_kb": kb},
                )
            ],
            sample_rows=[],
            suggested_domain=domain,
            hygiene_warnings=[hint],
        )

    doc_exts = (".pdf", ".docx", ".pptx", ".html", ".htm")
    if lower.endswith(doc_exts):
        ext = "." + lower.rsplit(".", 1)[-1]
        kb = round(len(raw) / 1024.0, 1)
        return DatasetProfile(
            artifact_uri=artifact_uri,
            row_count=0,
            column_count=0,
            columns=[
                ColumnProfile(
                    name=f"unstructured_{ext.lstrip('.')}_document",
                    dtype=f"document ({kb} KB)",
                    null_count=0,
                    n_unique=1,
                    semantic_role="text",
                )
            ],
            sample_rows=[],
            suggested_domain="documents",
            hygiene_warnings=[
                "Unstructured document detected — call `run_document_extraction` (Docling) first to extract typed Parquet tables."
            ],
        )

    if lower.endswith(".parquet"):
        df = pl.read_parquet(io.BytesIO(raw))
    elif lower.endswith(".csv"):
        df = pl.read_csv(io.BytesIO(raw), infer_schema_length=5000, try_parse_dates=True)
    else:
        raise ValueError(f"Profiler expects .csv or .parquet, got: {artifact_uri}")

    n_rows = df.height
    cols: list[ColumnProfile] = []
    hygiene_warnings: list[str] = []
    regular_time_cols: list[str] = []
    has_row_uuid = False
    max_tail = 0

    for name, dtype in df.schema.items():
        s = df[name]
        dtype_str = str(dtype)
        low = name.lower()
        null_count = int(s.null_count())
        null_pct = round((null_count / max(n_rows, 1)) * 100.0, 2)
        non_null = s.drop_nulls()
        n_uniq = int(non_null.n_unique())
        tail_nulls = _compute_trailing_nulls(s, n_rows, null_count)
        max_tail = max(max_tail, tail_nulls)
        uniq_ratio = n_uniq / max(n_rows, 1)

        role: SemanticRole = "numeric"
        stats: dict[str, Any] = {}

        is_temp = dtype.is_temporal() or low in TEMPORAL_TOKENS
        if is_temp:
            role = "timestamp"
            if non_null.len() > 0:
                stats = {"min": str(non_null.min()), "max": str(non_null.max())}
            if _is_regular_time_axis(df, name):
                regular_time_cols.append(name)
        elif low in SERIES_ID_TOKENS and uniq_ratio <= 0.5:
            role = "series_id"
            vc = non_null.cast(pl.String).value_counts(sort=True).head(5)
            stats = {"top_series": {str(r[vc.columns[0]]): int(r[vc.columns[1]]) for r in vc.to_dicts()}}
        elif n_uniq <= 1 and null_count == 0:
            role = "constant"
            hygiene_warnings.append(f"Column '{name}' has a single constant value and carries zero signal.")
        elif (
            (dtype == pl.String and uniq_ratio > 0.92 and n_rows >= 20)
            or ((low in ID_TOKENS or low.endswith(("_id", "_uuid"))) and uniq_ratio > 0.95 and n_rows >= 20)
        ):
            role = "identifier"
            has_row_uuid = True
            hygiene_warnings.append(
                f"Column '{name}' is a unique row identifier ({uniq_ratio:.0%} unique) — exclude from features."
            )
        elif n_uniq == 2 and (dtype == pl.Boolean or dtype == pl.String or dtype.is_integer() or tail_nulls > 0):
            role = "binary_flag"
            vc = non_null.cast(pl.String).value_counts(sort=True).head(2)
            stats = {"class_counts": {str(r[vc.columns[0]]): int(r[vc.columns[1]]) for r in vc.to_dicts()}}
        elif dtype.is_numeric():
            role = "numeric"
            finite = non_null.cast(pl.Float64)
            finite = finite.filter(finite.is_finite())
            if finite.len() > 0:
                stats = {
                    "min": round(float(finite.min()), 4),
                    "p50": round(float(finite.median()), 4),
                    "max": round(float(finite.max()), 4),
                    "mean": round(float(finite.mean()), 4),
                }
        else:
            role = "categorical" if n_uniq <= max(30, n_rows // 5) else "text"
            vc = non_null.cast(pl.String).value_counts(sort=True).head(4)
            stats = {"top_values": {str(r[vc.columns[0]]): int(r[vc.columns[1]]) for r in vc.to_dicts()}}

        cols.append(
            ColumnProfile(
                name=name,
                dtype=dtype_str,
                null_count=null_count,
                null_pct=null_pct,
                n_unique=n_uniq,
                unlabeled_tail_rows=tail_nulls,
                semantic_role=role,
                summary_stats=stats,
            )
        )

    # Determine whether any non-temporal column has a clean contiguous unlabeled scoring tail
    tail_target_cols = [
        c
        for c in cols
        if c.semantic_role not in {"identifier", "series_id", "timestamp", "constant"}
        and c.unlabeled_tail_rows >= 3
        and c.null_count < n_rows
        and (c.unlabeled_tail_rows / max(c.null_count, 1)) >= 0.85
    ]

    has_explicit_tabular_target = any(
        (c.name.lower() in STRICT_TABULAR_TARGET_TOKENS and c.semantic_role in {"binary_flag", "categorical", "numeric"})
        or (c.name.lower() in TABULAR_TARGET_TOKENS and c.semantic_role in {"binary_flag", "categorical"})
        for c in cols
    )
    has_numeric_value_col = any(c.semantic_role == "numeric" for c in cols)

    if regular_time_cols and has_numeric_value_col and not has_row_uuid and not tail_target_cols and not has_explicit_tabular_target:
        suggested = "forecasting"
    else:
        suggested = "tabular"

    # Rank candidate targets
    candidates: list[TargetCandidate] = []
    seen_targets: set[str] = set()

    def _infer_col_task(c: ColumnProfile) -> Literal["forecasting", "binary", "multiclass", "regression"]:
        if suggested == "forecasting":
            return "forecasting"
        if c.semantic_role == "binary_flag" or c.n_unique == 2:
            return "binary"
        if c.semantic_role == "categorical" or (c.n_unique <= 12 and "int" in c.dtype.lower()):
            return "multiclass"
        return "regression"

    for c in tail_target_cols:
        labeled_n = n_rows - c.null_count
        candidates.append(
            TargetCandidate(
                column=c.name,
                inferred_task=_infer_col_task(c),
                confidence="high",
                unlabeled_tail_rows=c.unlabeled_tail_rows,
                reason=(
                    f"Contains {c.unlabeled_tail_rows} contiguous unlabeled rows at the bottom waiting to be scored "
                    f"({labeled_n} labeled context rows)."
                ),
            )
        )
        seen_targets.add(c.name)

    target_vocab = FORECAST_TARGET_TOKENS if suggested == "forecasting" else (TABULAR_TARGET_TOKENS | {"price"})
    for c in cols:
        if c.name in seen_targets or c.semantic_role in {"identifier", "series_id", "timestamp", "constant", "text"}:
            continue
        if c.name.lower() in target_vocab:
            candidates.append(
                TargetCandidate(
                    column=c.name,
                    inferred_task=_infer_col_task(c),
                    confidence="high",
                    unlabeled_tail_rows=c.unlabeled_tail_rows,
                    reason=f"Column name '{c.name}' matches standard {suggested} target semantics.",
                )
            )
            seen_targets.add(c.name)

    if not candidates:
        for c in reversed(cols):
            if c.semantic_role in {"binary_flag", "numeric", "categorical"}:
                candidates.append(
                    TargetCandidate(
                        column=c.name,
                        inferred_task=_infer_col_task(c),
                        confidence="medium",
                        unlabeled_tail_rows=c.unlabeled_tail_rows,
                        reason="Rightmost non-identifier outcome column.",
                    )
                )
                break

    # Pre-run post-event missingness & target-clone leak check against top tabular candidate
    if suggested == "tabular" and candidates and n_rows >= 20:
        top_t = candidates[0].column
        t_series = df[top_t]
        labeled_df = df.filter(t_series.is_not_null())
        if labeled_df.height >= 20:
            t_col = labeled_df[top_t]
            if t_col.dtype.is_numeric():
                y_arr = t_col.cast(pl.Float64).to_numpy()
            else:
                _, y_inv = np.unique(t_col.cast(pl.String).to_list(), return_inverse=True)
                y_arr = y_inv.astype(float)
            y_std = float(np.std(y_arr))
            if y_std > 1e-8:
                for c in cols:
                    if c.name == top_t or c.semantic_role in {"identifier", "constant"}:
                        continue
                    s_lab = labeled_df[c.name]
                    null_mask = s_lab.is_null().cast(pl.Float64).to_numpy()
                    if 0.0 < float(np.std(null_mask)):
                        corr = abs(float(np.corrcoef(null_mask, y_arr)[0, 1]))
                        if corr >= 0.95:
                            hygiene_warnings.append(
                                f"Potential post-event missingness leak in '{c.name}' "
                                f"(null pattern correlates |r|={corr:.3f} with '{top_t}')."
                            )

    tail_rows = _json_clean_rows(df.tail(3).to_dicts()) if max_tail > 0 else []

    if suggested == "tabular" and _is_causal_uplift_sheet(df):
        suggested = "causal"
        hygiene_warnings.insert(
            0,
            "Causal intervention / promo uplift table detected (binary treatment/offer column + outcome + covariates) — call `run_causal_uplift_analysis` (CausalPFN) to de-confound historical bias and segment customers into Persuadables vs. Sure Things (`causal_uplift.parquet`).",
        )

    if suggested == "tabular" and _is_prescriptive_optimization_sheet(df):
        suggested = "optimization"
        hygiene_warnings.insert(
            0,
            "Prescriptive decision & resource allocation table detected (unit costs, unit profit/returns, and min/max demand or capacity limits) — call `run_prescriptive_optimization` (HiGHS MILP Solver) to compute the mathematically optimal integer/continuous allocation plan (`optimal_plan.parquet`).",
        )

    return DatasetProfile(
        artifact_uri=artifact_uri,
        row_count=n_rows,
        column_count=df.width,
        columns=cols,
        sample_rows=_json_clean_rows(df.head(4).to_dicts()),
        tail_sample_rows=tail_rows,
        suggested_domain=suggested,
        candidate_targets=candidates[:3],
        hygiene_warnings=hygiene_warnings,
    )


class ServiceRegistryClient:
    """Calls independent BentoML/FastAPI inference microservices locally or in the cloud."""

    def __init__(
        self,
        services: dict[str, RegisteredService],
        transports: dict[str, httpx.AsyncBaseTransport] | None = None,
    ) -> None:
        self.services = services
        self._transports = transports or {}

    def _client(self, service_id: str) -> tuple[RegisteredService, httpx.AsyncClient]:
        if service_id not in self.services:
            raise KeyError(f"Service '{service_id}' is not enabled in services_registry.yaml")
        svc = self.services[service_id]
        transport = self._transports.get(service_id)
        client = httpx.AsyncClient(
            base_url=svc.base_url,
            timeout=svc.timeout_s,
            transport=transport,
        )
        return svc, client

    async def list_capabilities(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for sid, svc in self.services.items():
            _, client = self._client(sid)
            async with client:
                try:
                    resp = await client.get("/v1/capabilities")
                    resp.raise_for_status()
                    spec = CapabilitySpec.model_validate(resp.json())
                    results.append({**spec.model_dump(), "status": "online", "endpoint": svc.base_url})
                except (TenantAccessDeniedError, GpuQuotaExceededError):
                    raise
                except Exception as exc:
                    results.append(
                        {
                            "service_id": sid,
                            "display_name": svc.display_name,
                            "domain": svc.domain,
                            "status": "offline",
                            "endpoint": svc.base_url,
                            "error": str(exc),
                        }
                    )
        return results

    async def validate(
        self,
        service_id: str,
        input_uri: str,
        parameters: dict[str, Any] | None = None,
    ) -> ValidateResponse:
        _, client = self._client(service_id)
        req = ValidateRequest(input_uri=input_uri, parameters=parameters or {})
        async with client:
            resp = await client.post("/v1/validate", json=req.model_dump())
            resp.raise_for_status()
            return ValidateResponse.model_validate(resp.json())

    async def predict(
        self,
        service_id: str,
        input_uri: str,
        hardware_bracket: HardwareBracket = "gpu_pro_24gb",
        parameters: dict[str, Any] | None = None,
        context_notes: str | None = None,
    ) -> PredictResponse:
        # _auto_release_coder_vram: if switching away from 20GB svc-coder to any other GPU-1 specialist, put svc-coder to sleep first!
        verify_s3_uri_access(input_uri)
        await consume_gpu_quota_for_service(service_id)
        if service_id not in {"svc-coder", "svc-optimizer"} and "svc-coder" in self.services and "svc-coder" not in self._transports:
            coder_cfg = self.services["svc-coder"]
            try:
                async with httpx.AsyncClient(timeout=6.0) as _lease_client:
                    _hr = await _lease_client.get(f"{coder_cfg.base_url}/v1/health")
                    if _hr.status_code == 200 and _hr.json().get("models_loaded") is True:
                        await _lease_client.post(f"{coder_cfg.base_url}/v1/offload")
            except (TenantAccessDeniedError, GpuQuotaExceededError):
                raise
            except Exception:
                pass
        _, client = self._client(service_id)
        req_id = f"run_{uuid.uuid4().hex[:10]}"
        req = PredictRequest(
            request_id=req_id,
            input_uri=input_uri,
            output_prefix=f"runs/{req_id}",
            hardware_bracket=hardware_bracket,
            parameters=parameters or {},
            context_notes=context_notes,
        )
        async with client:
            resp = await client.post("/v1/predict", json=req.model_dump())
            resp.raise_for_status()
            return PredictResponse.model_validate(resp.json())
