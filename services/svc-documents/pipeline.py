from __future__ import annotations

import inspect
import io
from pathlib import Path
import re
import tempfile
import time
from typing import Any

import pandas as pd
import polars as pl
import torch
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.document_converter import DocumentConverter, PdfFormatOption

try:
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
except ImportError:  # pragma: no cover
    from docling.datamodel.pipeline_options import AcceleratorDevice, AcceleratorOptions  # type: ignore[no-redef]

from rampage_contracts import (
    ArtifactStore,
    DocumentSummary,
    ExtractedTableInfo,
    PredictRequest,
    PredictResponse,
    ValidateRequest,
    ValidateResponse,
    ValidationIssue,
)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".html", ".htm", ".png", ".jpg", ".jpeg"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}

_CONVERTER_CACHE: dict[tuple[str, bool], DocumentConverter] = {}


def _get_converter(device_str: str, do_ocr: bool) -> DocumentConverter:
    key = (device_str, do_ocr)
    if key in _CONVERTER_CACHE:
        return _CONVERTER_CACHE[key]

    accel_device = AcceleratorDevice.CUDA if device_str == "cuda" else AcceleratorDevice.CPU
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = do_ocr
    pipeline_options.do_table_structure = True

    if hasattr(pipeline_options, "generate_page_images"):
        pipeline_options.generate_page_images = False
    if hasattr(pipeline_options, "generate_picture_images"):
        pipeline_options.generate_picture_images = False
    if hasattr(pipeline_options, "accelerator_options"):
        pipeline_options.accelerator_options = AcceleratorOptions(
            num_threads=8,
            device=accel_device,
        )

    t_opts = getattr(pipeline_options, "table_structure_options", None)
    if t_opts is not None:
        if hasattr(t_opts, "do_cell_matching"):
            t_opts.do_cell_matching = True
        if hasattr(t_opts, "mode"):
            t_opts.mode = TableFormerMode.ACCURATE

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )
    _CONVERTER_CACHE[key] = converter
    return converter


def _sanitize_column_names(raw_cols: list[Any]) -> list[str]:
    clean_names: list[str] = []
    seen: dict[str, int] = {}
    for idx, col in enumerate(raw_cols):
        text = str(col or "").strip()
        text = re.sub(r"\([^)]*\)", "", text)
        text = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
        if not text or text.isdigit():
            text = f"col_{idx + 1}"
        count = seen.get(text, 0)
        seen[text] = count + 1
        clean_names.append(text if count == 0 else f"{text}_{count + 1}")
    return clean_names


def _clean_and_type_dataframe(pdf_df: pd.DataFrame) -> pl.DataFrame:
    if pdf_df.empty:
        return pl.DataFrame()

    df = pdf_df.copy()

    # Auto-promote row 0 if TableFormer returned numeric column indices [0, 1, 2, ...]
    if len(df) >= 2 and all(isinstance(c, int) or str(c).strip().isdigit() for c in df.columns):
        first_row = [str(v or "").strip() for v in df.iloc[0].tolist()]
        alpha_cells = sum(bool(re.search(r"[a-zA-Z]", cell)) for cell in first_row)
        if alpha_cells >= max(1, len(first_row) // 2):
            df.columns = first_row
            df = df.iloc[1:].reset_index(drop=True)

    df.columns = _sanitize_column_names(list(df.columns))

    for col in df.columns:
        df[col] = df[col].map(
            lambda x: None
            if x is None or str(x).strip() in {"", "—", "-", "N/A", "nan", "None"}
            else str(x).strip()
        )
    df = df.dropna(how="all").dropna(axis=1, how="all")
    if df.empty or len(df.columns) == 0:
        return pl.DataFrame()

    series_list: list[pl.Series] = []
    for col in df.columns:
        raw_vals = df[col].tolist()
        non_null = [v for v in raw_vals if v is not None]
        if not non_null:
            continue

        def _strip_num(v: str | None) -> str | None:
            if v is None:
                return None
            s = re.sub(r"[$€£,\s]", "", v)
            if s.endswith("%"):
                s = s[:-1]
            if s.startswith("(") and s.endswith(")"):
                s = "-" + s[1:-1]
            return s

        stripped = [_strip_num(v) for v in raw_vals]
        num_parsed = pd.to_numeric(pd.Series(stripped, dtype="object"), errors="coerce")
        valid_ratio = float(num_parsed.notna().sum()) / max(len(non_null), 1)

        if valid_ratio >= 0.85:
            arr = num_parsed.to_numpy(dtype="float64", copy=True)
            finite_vals = arr[pd.notna(arr)]
            if len(finite_vals) > 0 and bool((finite_vals % 1.0 == 0.0).all()):
                int_vals = [int(round(x)) if pd.notna(x) else None for x in arr]
                series_list.append(pl.Series(name=col, values=int_vals, strict=False))
            else:
                float_vals = [float(x) if pd.notna(x) else None for x in arr]
                series_list.append(pl.Series(name=col, values=float_vals, strict=False))
            continue

        if any(tok in col for tok in ("date", "dt", "day", "time", "month")) or re.match(
            r"^\d{4}-\d{2}-\d{2}", non_null[0]
        ):
            dt_parsed = pd.to_datetime(pd.Series(raw_vals, dtype="object"), errors="coerce", format="mixed")
            dt_ratio = float(dt_parsed.notna().sum()) / max(len(non_null), 1)
            if dt_ratio >= 0.85:
                iso_dates = [ts.date().isoformat() if pd.notna(ts) else None for ts in dt_parsed]
                series_list.append(pl.Series(name=col, values=iso_dates, strict=False).str.to_date(strict=False))
                continue

        series_list.append(pl.Series(name=col, values=raw_vals, strict=False))

    return pl.DataFrame(series_list) if series_list else pl.DataFrame()


def _export_docling_table(table: Any, doc: Any) -> pd.DataFrame:
    sig = inspect.signature(table.export_to_dataframe)
    if "doc" in sig.parameters:
        return table.export_to_dataframe(doc=doc)
    return table.export_to_dataframe()


def _get_page_count(doc: Any) -> int:
    attr = getattr(doc, "num_pages", None)
    if callable(attr):
        return max(int(attr()), 1)
    if isinstance(attr, int):
        return max(attr, 1)
    pages = getattr(doc, "pages", None)
    return max(len(pages), 1) if pages else 1


def _ext_from_uri(uri: str) -> str:
    return Path(uri.split("?", 1)[0]).suffix.lower()


def validate_document(store: ArtifactStore, req: ValidateRequest) -> ValidateResponse:
    ext = _ext_from_uri(req.input_uri)
    issues: list[ValidationIssue] = []
    if ext not in SUPPORTED_EXTENSIONS:
        issues.append(
            ValidationIssue(
                severity="error",
                code="UNSUPPORTED_EXTENSION",
                message=f"Extension '{ext}' is not supported. Expected one of {sorted(SUPPORTED_EXTENSIONS)}.",
            )
        )
        return ValidateResponse(valid=False, issues=issues)

    try:
        raw = store.download_bytes(req.input_uri)
    except Exception as exc:
        return ValidateResponse(
            valid=False,
            issues=[ValidationIssue(severity="error", code="LOAD_ERROR", message=str(exc))],
        )

    if len(raw) < 16:
        return ValidateResponse(
            valid=False,
            issues=[ValidationIssue(severity="error", code="EMPTY_DOCUMENT", message="Uploaded document is empty.")],
        )

    return ValidateResponse(
        valid=True,
        inferred_schema={"file_extension": ext, "size_bytes": str(len(raw))},
        row_count=0,
        issues=issues,
    )


def run_document_extraction(store: ArtifactStore, req: PredictRequest) -> PredictResponse:
    t0 = time.perf_counter()
    warnings: list[str] = []
    try:
        ext = _ext_from_uri(req.input_uri)
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported document extension '{ext}'.")

        raw = store.download_bytes(req.input_uri)
        device = "cpu" if req.hardware_bracket == "cpu" or not torch.cuda.is_available() else "cuda"

        explicit_ocr = req.parameters.get("do_ocr")
        initial_ocr = bool(explicit_ocr) if explicit_ocr is not None else (ext in IMAGE_EXTENSIONS)

        with tempfile.TemporaryDirectory() as tmpdir:
            doc_path = Path(tmpdir) / f"source{ext}"
            doc_path.write_bytes(raw)

            converter = _get_converter(device, do_ocr=initial_ocr)
            conv_res = converter.convert(doc_path)
            doc = conv_res.document
            markdown_text = doc.export_to_markdown()

            if (
                ext == ".pdf"
                and explicit_ocr is None
                and not initial_ocr
                and len(markdown_text.strip()) < 30
                and len(getattr(doc, "tables", []) or []) == 0
            ):
                warnings.append("Detected scanned PDF without text layer; automatically re-ran with OCR enabled.")
                converter_ocr = _get_converter(device, do_ocr=True)
                conv_res = converter_ocr.convert(doc_path)
                doc = conv_res.document
                markdown_text = doc.export_to_markdown()
                initial_ocr = True

        page_count = _get_page_count(doc)
        prefix = req.output_prefix.strip("/")
        md_uri = store.upload_bytes(
            markdown_text.encode("utf-8"),
            f"{prefix}/document.md",
            content_type="text/markdown; charset=utf-8",
        )

        extracted_tables: list[ExtractedTableInfo] = []
        canvas_tables: list[dict[str, Any]] = []

        for table_item in getattr(doc, "tables", []) or []:
            raw_pdf_df = _export_docling_table(table_item, doc)
            clean_pl_df = _clean_and_type_dataframe(raw_pdf_df)
            if clean_pl_df.height == 0 or clean_pl_df.width == 0:
                continue

            prov_list = getattr(table_item, "prov", None) or []
            pages = sorted({int(p.page_no) for p in prov_list if getattr(p, "page_no", None) is not None})
            page_no = pages[0] if pages else 1

            t_idx = len(extracted_tables)
            pq_buf = io.BytesIO()
            clean_pl_df.write_parquet(pq_buf)
            pq_uri = store.upload_bytes(
                pq_buf.getvalue(),
                f"{prefix}/table_{t_idx}.parquet",
                content_type="application/octet-stream",
            )

            col_names = list(clean_pl_df.columns)
            extracted_tables.append(
                ExtractedTableInfo(
                    table_index=t_idx,
                    page_number=page_no,
                    row_count=clean_pl_df.height,
                    column_count=clean_pl_df.width,
                    columns=col_names,
                    parquet_uri=pq_uri,
                )
            )

            preview_dicts = [
                {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in row.items()}
                for row in clean_pl_df.head(40).to_dicts()
            ]

            canvas_tables.append(
                {
                    "table_index": t_idx,
                    "page_number": page_no,
                    "row_count": clean_pl_df.height,
                    "column_count": clean_pl_df.width,
                    "columns": col_names,
                    "dtypes": {k: str(dt) for k, dt in clean_pl_df.schema.items()},
                    "parquet_uri": pq_uri,
                    "preview_rows": preview_dicts,
                }
            )

        primary_table: ExtractedTableInfo | None = None
        if extracted_tables:
            req_idx = req.parameters.get("table_index")
            if isinstance(req_idx, int) and 0 <= req_idx < len(extracted_tables):
                primary_table = extracted_tables[req_idx]
            else:
                primary_table = max(
                    extracted_tables,
                    key=lambda t: (t.column_count >= 2, t.row_count * t.column_count),
                )
        else:
            warnings.append("No structured tables were detected in the document; full Markdown text was extracted.")

        model_label = "IBM-Docling (Layout + TableFormer + OCR)" if initial_ocr else "IBM-Docling (Layout + TableFormer)"
        canvas_uri = store.put_json(
            {
                "chart_type": "document_extraction",
                "model_used": model_label,
                "page_count": page_count,
                "tables_extracted": len(extracted_tables),
                "primary_table_index": primary_table.table_index if primary_table else None,
                "primary_table_uri": primary_table.parquet_uri if primary_table else None,
                "markdown_uri": md_uri,
                "markdown_preview": markdown_text[:6000],
                "tables": canvas_tables,
            },
            f"{prefix}/canvas.json",
        )

        summary = DocumentSummary(
            model_used=model_label,
            page_count=page_count,
            tables_extracted=len(extracted_tables),
            primary_table_uri=primary_table.parquet_uri if primary_table else None,
            primary_table_rows=primary_table.row_count if primary_table else 0,
            primary_table_columns=primary_table.columns if primary_table else [],
            markdown_uri=md_uri,
            tables=extracted_tables,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=primary_table.parquet_uri if primary_table else None,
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
