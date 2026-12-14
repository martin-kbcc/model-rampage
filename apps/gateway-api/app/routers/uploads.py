from __future__ import annotations

from datetime import date, timedelta
import io
from pathlib import Path
import uuid

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.concierge.tools import DatasetProfile, profile_tabular_artifact
from rampage_contracts import ArtifactStore

router = APIRouter(prefix="/v1/uploads", tags=["uploads"])

PROFILABLE_EXTS = (".csv", ".parquet", ".pdf", ".md", ".markdown", ".txt", ".rst", ".py", ".sql", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go", ".java", ".cpp", ".c", ".h", ".yaml", ".yml", ".toml", ".sh", ".docx", ".pptx", ".html", ".htm", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".mp4", ".mov", ".avi", ".mkv", ".webm", ".wav", ".flac", ".ogg", ".mp3", ".m4a", ".tif", ".tiff", ".npz", ".npy", ".zip", ".sqlite", ".db")


class PresignRequest(BaseModel):
    filename: str
    content_type: str = "text/csv"


class PresignResponse(BaseModel):
    upload_url: str
    artifact_uri: str
    object_key: str


class DirectUploadResponse(BaseModel):
    artifact_uri: str
    filename: str
    profile: DatasetProfile | None = None


def _generate_sample_invoice_demand_pdf() -> bytes:
    """Builds a 2-page PDF: Page 1 wholesale invoice summary + Page 2 unsplit 42-day (6-week) SKU demand table."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=LETTER, topMargin=24, bottomMargin=24)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("ACME ROASTERY SUPPLY — Q4 WHOLESALE INVOICE & DEMAND LEDGER", styles["Title"]),
        Paragraph(
            "Page 1 summarizes wholesale invoice billing; Page 2 contains 42 days (6 full weeks) of verified "
            "daily SKU demand ready for DuckDB SQL queries and Chronos-3 forecasting.",
            styles["Normal"],
        ),
        Spacer(1, 12),
        Paragraph("Table 1: Wholesale Invoice Line Summary", styles["Heading2"]),
        Spacer(1, 6),
    ]
    inv_rows = [
        ["Line ID", "SKU", "Category", "Cases", "Unit Price ($)", "Total ($)"],
        ["INV-101", "SKU_ARABICA_1KG", "Whole Bean", "140", "$18.50", "$2,590.00"],
        ["INV-102", "SKU_ESPRESSO_PODS", "Capsules", "320", "$12.00", "$3,840.00"],
        ["INV-103", "SKU_COLD_BREW_PACK", "Ready-To-Drink", "110", "$24.00", "$2,640.00"],
    ]
    t1 = Table(inv_rows, hAlign="LEFT")
    t1.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#64748b")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend(
        [
            t1,
            PageBreak(),
            Paragraph("Table 2: Daily Warehouse SKU Demand (42-Day Telemetry)", styles["Heading2"]),
            Spacer(1, 4),
        ]
    )

    demand_rows = [["Date", "SKU", "Demand", "Promo Active", "Revenue ($)"]]
    start_dt = date(2026, 10, 25)
    for idx in range(42):
        d_iso = (start_dt + timedelta(days=idx)).isoformat()
        promo = "1" if (idx % 7 in {5, 6}) else "0"
        demand = 155 + idx * 2 + (34 if promo == "1" else 0)
        rev = demand * 18.5
        demand_rows.append([d_iso, "SKU_ARABICA_1KG", f"{demand:,}", promo, f"${rev:,.2f}"])

    t2 = Table(demand_rows, hAlign="LEFT", repeatRows=1)
    t2.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#94a3b8")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("LEADING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 1.8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8),
            ]
        )
    )
    story.append(t2)
    doc.build(story)
    return buf.getvalue()


@router.post("/presign", response_model=PresignResponse)
def create_presigned_upload(req: PresignRequest) -> PresignResponse:
    store = ArtifactStore()
    store.ensure_bucket()
    safe_name = Path(req.filename).name
    key = f"uploads/{uuid.uuid4().hex[:12]}_{safe_name}"
    url, uri = store.presign_upload(key, content_type=req.content_type)
    return PresignResponse(upload_url=url, artifact_uri=uri, object_key=key)


@router.post("/direct", response_model=DirectUploadResponse)
async def upload_file_direct(file: UploadFile = File(...)) -> DirectUploadResponse:
    store = ArtifactStore()
    store.ensure_bucket()
    safe_name = Path(file.filename or "dataset.csv").name
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    key = f"uploads/{uuid.uuid4().hex[:12]}_{safe_name}"
    uri = store.upload_bytes(
        raw,
        key,
        content_type=file.content_type or "application/octet-stream",
    )
    profile = None
    if safe_name.lower().endswith(PROFILABLE_EXTS):
        profile = profile_tabular_artifact(store, uri)
    return DirectUploadResponse(artifact_uri=uri, filename=safe_name, profile=profile)


@router.post("/sample-pdf", response_model=DirectUploadResponse)
def create_sample_pdf_upload() -> DirectUploadResponse:
    store = ArtifactStore()
    store.ensure_bucket()
    filename = "sample_q4_invoice_and_demand.pdf"
    pdf_bytes = _generate_sample_invoice_demand_pdf()
    key = f"uploads/{uuid.uuid4().hex[:12]}_{filename}"
    uri = store.upload_bytes(pdf_bytes, key, content_type="application/pdf")
    profile = profile_tabular_artifact(store, uri)
    return DirectUploadResponse(artifact_uri=uri, filename=filename, profile=profile)



def _generate_sample_brushed_metal_crack_png(size: int = 512) -> bytes:
    from PIL import Image, ImageDraw, ImageFilter
    import numpy as np

    rng = np.random.default_rng(42)
    pad = 48
    H, W = size + 2 * pad, size + 2 * pad
    noise = rng.normal(0.0, 1.0, (H, W)).astype(np.float32)
    k_long = np.exp(-0.5 * (np.arange(-24, 25) / 11.0) ** 2)
    k_long /= k_long.sum()
    streaks = np.apply_along_axis(lambda m: np.convolve(m, k_long, mode="same"), axis=1, arr=noise)
    streaks = streaks[pad : pad + size, pad : pad + size]
    streaks = (streaks - streaks.mean()) / max(float(streaks.std()), 1e-5)

    fine = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)
    k_short = np.ones(7, dtype=np.float32) / 7.0
    fine_s = np.apply_along_axis(lambda m: np.convolve(m, k_short, mode="same"), axis=1, arr=fine)
    fine_s = (fine_s - fine_s.mean()) / max(float(fine_s.std()), 1e-5)

    lum = 172.0 + 13.0 * streaks + 5.0 * fine_s
    rgb = np.stack([np.clip(lum - 3, 0, 255), np.clip(lum, 0, 255), np.clip(lum + 5, 0, 255)], axis=-1).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB")

    overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    dcx, dcy = 368, 176
    od.ellipse([dcx - 34, dcy - 26, dcx + 36, dcy + 28], fill=(92, 46, 18, 165))
    od.ellipse([dcx - 20, dcy - 15, dcx + 22, dcy + 16], fill=(20, 16, 15, 240))
    od.line([(dcx - 46, dcy + 19), (dcx - 11, dcy + 4), (dcx + 47, dcy - 25)], fill=(12, 10, 10, 255), width=4)
    od.line([(dcx - 26, dcy - 24), (dcx + 2, dcy - 1), (dcx + 31, dcy + 26)], fill=(28, 18, 14, 235), width=3)
    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=0.9))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@router.post("/sample-vision", response_model=DirectUploadResponse)
def create_sample_vision_upload() -> DirectUploadResponse:
    store = ArtifactStore()
    store.ensure_bucket()
    filename = "sample_brushed_metal_crack.png"
    png_bytes = _generate_sample_brushed_metal_crack_png()
    key = f"uploads/{uuid.uuid4().hex[:12]}_{filename}"
    uri = store.upload_bytes(png_bytes, key, content_type="image/png")
    profile = profile_tabular_artifact(store, uri)
    return DirectUploadResponse(artifact_uri=uri, filename=filename, profile=profile)



def _generate_sample_dense_conveyor_png(size: int = 640) -> bytes:
    import sys
    from pathlib import Path as _P

    seg_dir = str(_P(__file__).resolve().parents[4] / "services" / "svc-vision-segment")
    if seg_dir not in sys.path:
        sys.path.insert(0, seg_dir)
    from segment_fixtures import build_dense_conveyor_count_png

    return build_dense_conveyor_count_png(orange_count=22, green_apple_count=8, size=size, seed=42)


@router.post("/sample-segment", response_model=DirectUploadResponse)
def create_sample_segment_upload() -> DirectUploadResponse:
    store = ArtifactStore()
    store.ensure_bucket()
    filename = "sample_conveyor_30_produce_items.png"
    png_bytes = _generate_sample_dense_conveyor_png()
    key = f"uploads/{uuid.uuid4().hex[:12]}_{filename}"
    uri = store.upload_bytes(png_bytes, key, content_type="image/png")
    profile = profile_tabular_artifact(store, uri)
    return DirectUploadResponse(artifact_uri=uri, filename=filename, profile=profile)



def _generate_sample_metric_3d_bay_png() -> bytes:
    import sys
    from pathlib import Path as _P

    geo_dir = str(_P(__file__).resolve().parents[4] / "services" / "svc-geometry-3d")
    if geo_dir not in sys.path:
        sys.path.insert(0, geo_dir)
    from geometry_fixtures import build_metric_3d_bay_png

    return build_metric_3d_bay_png(width=640, height=480, fov_x_deg=62.0)


@router.post("/sample-geometry", response_model=DirectUploadResponse)
def create_sample_geometry_upload() -> DirectUploadResponse:
    store = ArtifactStore()
    store.ensure_bucket()
    filename = "sample_metric_3d_lab_bay.png"
    png_bytes = _generate_sample_metric_3d_bay_png()
    key = f"uploads/{uuid.uuid4().hex[:12]}_{filename}"
    uri = store.upload_bytes(png_bytes, key, content_type="image/png")
    profile = profile_tabular_artifact(store, uri)
    return DirectUploadResponse(artifact_uri=uri, filename=filename, profile=profile)



def _generate_sample_multivariate_telemetry_csv() -> bytes:
    import sys
    from pathlib import Path as _P

    tel_dir = str(_P(__file__).resolve().parents[4] / "services" / "svc-telemetry")
    if tel_dir not in sys.path:
        sys.path.insert(0, tel_dir)
    from telemetry_fixtures import build_multivariate_cascade_csv

    return build_multivariate_cascade_csv(n_steps=320, seed=42)


@router.post("/sample-telemetry", response_model=DirectUploadResponse)
def create_sample_telemetry_upload() -> DirectUploadResponse:
    store = ArtifactStore()
    store.ensure_bucket()
    filename = "sample_10sensor_payment_cascade.csv"
    csv_bytes = _generate_sample_multivariate_telemetry_csv()
    key = f"uploads/{uuid.uuid4().hex[:12]}_{filename}"
    uri = store.upload_bytes(csv_bytes, key, content_type="text/csv")
    profile = profile_tabular_artifact(store, uri)
    return DirectUploadResponse(artifact_uri=uri, filename=filename, profile=profile)



def _generate_sample_fintech_relational_zip() -> bytes:
    import sys
    from pathlib import Path as _P

    rel_dir = str(_P(__file__).resolve().parents[4] / "services" / "svc-relational")
    if rel_dir not in sys.path:
        sys.path.insert(0, rel_dir)
    from relational_fixtures import build_fintech_relational_zip

    return build_fintech_relational_zip(n_labeled=320, n_unlabeled=40, seed=42)


@router.post("/sample-relational", response_model=DirectUploadResponse)
def create_sample_relational_upload() -> DirectUploadResponse:
    store = ArtifactStore()
    store.ensure_bucket()
    filename = "sample_fintech_4table_snowflake.zip"
    zip_bytes = _generate_sample_fintech_relational_zip()
    key = f"uploads/{uuid.uuid4().hex[:12]}_{filename}"
    uri = store.upload_bytes(zip_bytes, key, content_type="application/zip")
    profile = profile_tabular_artifact(store, uri)
    return DirectUploadResponse(artifact_uri=uri, filename=filename, profile=profile)



def _generate_sample_hls_multispectral_tiff() -> bytes:
    import sys
    from pathlib import Path as _P

    eo_dir = str(_P(__file__).resolve().parents[4] / "services" / "svc-eo-spectral")
    if eo_dir not in sys.path:
        sys.path.insert(0, eo_dir)
    from eo_fixtures import build_multitemporal_hls_burn_scar_tiff

    return build_multitemporal_hls_burn_scar_tiff(size=224, num_frames=4, inject_disturbance=True, seed=42)


@router.post("/sample-eo", response_model=DirectUploadResponse)
def create_sample_eo_upload() -> DirectUploadResponse:
    store = ArtifactStore()
    store.ensure_bucket()
    filename = "sample_hls_6band_4pass_burn_scar.tif"
    tiff_bytes = _generate_sample_hls_multispectral_tiff()
    key = f"uploads/{uuid.uuid4().hex[:12]}_{filename}"
    uri = store.upload_bytes(tiff_bytes, key, content_type="image/tiff")
    profile = profile_tabular_artifact(store, uri)
    return DirectUploadResponse(artifact_uri=uri, filename=filename, profile=profile)



def _fetch_or_build_sample_audio_wav() -> bytes:
    """Pulls the spoken 2-speaker + turbine-fault WAV from running svc-audio (:3010), with pure-stdlib fallback for offline unit tests."""
    import math as _math
    import os as _os
    import struct as _struct
    import urllib.request as _ureq
    import wave as _wave

    audio_url = _os.getenv("SVC_AUDIO_URL", "http://127.0.0.1:3010").rstrip("/") + "/v1/sample-audio"
    try:
        with _ureq.urlopen(audio_url, timeout=15.0) as resp:
            data = resp.read()
            if len(data) > 1024:
                return data
    except Exception:
        pass

    # Offline pure-stdlib 2-channel stereo WAV fallback for stubbed gateway unit tests
    sr = 16000
    n = sr * 4
    buf = io.BytesIO()
    with _wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            t = i / float(sr)
            l_val = int(9000 * _math.sin(2.0 * _math.pi * 220.0 * t)) if t < 1.8 else 0
            r_val = int(12000 * _math.sin(2.0 * _math.pi * 1400.0 * t)) if t >= 2.1 else 0
            frames.extend(_struct.pack("<hh", l_val, r_val))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


@router.post("/sample-audio", response_model=DirectUploadResponse)
def create_sample_audio_upload() -> DirectUploadResponse:
    store = ArtifactStore()
    store.ensure_bucket()
    filename = "sample_turbine_incident_call.wav"
    wav_bytes = _fetch_or_build_sample_audio_wav()
    key = f"uploads/{uuid.uuid4().hex[:12]}_{filename}"
    uri = store.upload_bytes(wav_bytes, key, content_type="audio/wav")
    profile = profile_tabular_artifact(store, uri)
    return DirectUploadResponse(artifact_uri=uri, filename=filename, profile=profile)



def _fetch_or_build_sample_video_mp4() -> bytes:
    """Pulls the 36-frame optical conveyor tracking MP4 from running svc-video-track (:3011), with minimal fallback for offline unit tests."""
    import os as _os
    import urllib.request as _ureq

    video_url = _os.getenv("SVC_VIDEO_TRACK_URL", "http://127.0.0.1:3011").rstrip("/") + "/v1/sample-video"
    try:
        with _ureq.urlopen(video_url, timeout=15.0) as resp:
            data = resp.read()
            if len(data) > 1024:
                return data
    except Exception:
        pass
    # Minimal ISO-BMFF ftyp box stub for offline gateway unit tests
    return b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + (b"\x00" * 2048)


@router.post("/sample-video", response_model=DirectUploadResponse)
def create_sample_video_upload() -> DirectUploadResponse:
    store = ArtifactStore()
    store.ensure_bucket()
    filename = "sample_conveyor_throughput.mp4"
    mp4_bytes = _fetch_or_build_sample_video_mp4()
    key = f"uploads/{uuid.uuid4().hex[:12]}_{filename}"
    uri = store.upload_bytes(mp4_bytes, key, content_type="video/mp4")
    profile = profile_tabular_artifact(store, uri)
    return DirectUploadResponse(artifact_uri=uri, filename=filename, profile=profile)



def _fetch_or_build_sample_optimization_csv() -> bytes:
    """Pulls the 18-SKU replenishment optimization CSV from svc-optimizer (:3012), with offline fallback for unit tests."""
    import os as _os
    import urllib.request as _ureq

    opt_url = _os.getenv("SVC_OPTIMIZER_URL", "http://127.0.0.1:3012").rstrip("/") + "/v1/sample-optimization"
    try:
        with _ureq.urlopen(opt_url, timeout=10.0) as resp:
            data = resp.read()
            if len(data) > 128:
                return data
    except Exception:
        pass

    return (
        "sku_id,product_name,category,unit_cost_usd,unit_profit_usd,min_safety_units,max_forecast_demand,pallet_m3_per_unit\n"
        "SKU_101,Espresso Machine Pro,Appliances,420.0,175.0,4,28,0.85\n"
        "SKU_201,Arabica Reserve 1kg,Consumables,14.0,13.5,40,260,0.015\n"
        "SKU_301,Precision Scale Digital,Accessories,45.0,38.0,10,95,0.018\n"
    ).encode("utf-8")


@router.post("/sample-optimization", response_model=DirectUploadResponse)
def create_sample_optimization_upload() -> DirectUploadResponse:
    store = ArtifactStore()
    store.ensure_bucket()
    filename = "sample_sku_replenishment_plan.csv"
    csv_bytes = _fetch_or_build_sample_optimization_csv()
    key = f"uploads/{uuid.uuid4().hex[:12]}_{filename}"
    uri = store.upload_bytes(csv_bytes, key, content_type="text/csv")
    profile = profile_tabular_artifact(store, uri)
    return DirectUploadResponse(artifact_uri=uri, filename=filename, profile=profile)



def _fetch_or_build_sample_causal_csv() -> bytes:
    """Pulls the 440-row confounded B2B promo uplift CSV from svc-causal (:3013), with offline fallback for unit tests."""
    import os as _os
    import urllib.request as _ureq

    causal_url = _os.getenv("SVC_CAUSAL_URL", "http://127.0.0.1:3013").rstrip("/") + "/v1/sample-causal"
    try:
        with _ureq.urlopen(causal_url, timeout=10.0) as resp:
            data = resp.read()
            if len(data) > 256:
                return data
    except Exception:
        pass

    lines = ["customer_id,plan_tier,tenure_months,monthly_spend_usd,engagement_index,price_sensitivity_index,support_calls_90d,promo_discount_sent,renewed"]
    for i in range(32):
        tr = i % 2
        ren = 1 if (i % 3 != 0) else 0
        lines.append(f"CUST_{100+i},Growth,{12+i},{210+i*5},{0.4 if ren else -0.6},{0.7 if tr else -0.3},{i%4},{tr},{ren}")
    return ("\n".join(lines) + "\n").encode("utf-8")


@router.post("/sample-causal", response_model=DirectUploadResponse)
def create_sample_causal_upload() -> DirectUploadResponse:
    store = ArtifactStore()
    store.ensure_bucket()
    filename = "sample_confounded_promo_uplift.csv"
    csv_bytes = _fetch_or_build_sample_causal_csv()
    key = f"uploads/{uuid.uuid4().hex[:12]}_{filename}"
    uri = store.upload_bytes(csv_bytes, key, content_type="text/csv")
    profile = profile_tabular_artifact(store, uri)
    return DirectUploadResponse(artifact_uri=uri, filename=filename, profile=profile)



def _fetch_or_build_sample_rag_zip() -> bytes:
    """Pulls the 5-file Enterprise Knowledge Pack (.zip with MSA, Cold-Chain SOP, Whisper Transcript Parquet & Policies) from svc-rag (:3014), with offline fallback."""
    import io as _sio
    import os as _os
    import urllib.request as _ureq
    import zipfile as _szf

    rag_url = _os.getenv("SVC_RAG_URL", "http://127.0.0.1:3014").rstrip("/") + "/v1/sample-rag"
    try:
        with _ureq.urlopen(rag_url, timeout=10.0) as resp:
            data = resp.read()
            if len(data) > 256:
                return data
    except Exception:
        pass

    buf = _sio.BytesIO()
    with _szf.ZipFile(buf, "w", compression=_szf.ZIP_DEFLATED) as zf:
        zf.writestr(
            "Master_Enterprise_MSA_2026.md",
            b"# Master MSA\n## Section 4. SLA\nBelow 99.50% uptime earns a 25% fee credit. Breach notice within 12 hours.",
        )
        zf.writestr(
            "Warehouse_ColdChain_SOP_v4.txt",
            b"SOP-CC-404: Excursions above +8.5 C longer than 18 minutes require Quarantine Form QF-88B.",
        )
    return buf.getvalue()


@router.post("/sample-rag", response_model=DirectUploadResponse)
def create_sample_rag_upload() -> DirectUploadResponse:
    store = ArtifactStore()
    store.ensure_bucket()
    filename = "sample_enterprise_knowledge_pack.zip"
    zip_bytes = _fetch_or_build_sample_rag_zip()
    key = f"uploads/{uuid.uuid4().hex[:12]}_{filename}"
    uri = store.upload_bytes(zip_bytes, key, content_type="application/zip")
    profile = profile_tabular_artifact(store, uri)
    return DirectUploadResponse(artifact_uri=uri, filename=filename, profile=profile)



def _fetch_or_build_sample_coder_zip() -> bytes:
    """Pulls the 5-file buggy B2B Invoice Reconciler Python repo (.zip with failing pytest suite) from svc-coder (:3015), with offline fallback."""
    import io as _cio
    import os as _os
    import urllib.request as _ureq
    import zipfile as _czf

    coder_url = _os.getenv("SVC_CODER_URL", "http://127.0.0.1:3015").rstrip("/") + "/v1/sample-coder"
    try:
        with _ureq.urlopen(coder_url, timeout=10.0) as resp:
            data = resp.read()
            if len(data) > 256:
                return data
    except Exception:
        pass

    buf = _cio.BytesIO()
    with _czf.ZipFile(buf, "w", compression=_czf.ZIP_DEFLATED) as zf:
        zf.writestr("src/reconciler.py", b"def calc_net(gross: float, disc: float) -> float:\n    return gross + disc\n")
        zf.writestr("tests/test_reconciler.py", b"from src.reconciler import calc_net\ndef test_net():\n    assert calc_net(100.0, 15.0) == 85.0\n")
    return buf.getvalue()


@router.post("/sample-coder", response_model=DirectUploadResponse)
def create_sample_coder_upload() -> DirectUploadResponse:
    store = ArtifactStore()
    store.ensure_bucket()
    filename = "sample_buggy_revenue_etl_repo.zip"
    zip_bytes = _fetch_or_build_sample_coder_zip()
    key = f"uploads/{uuid.uuid4().hex[:12]}_{filename}"
    uri = store.upload_bytes(zip_bytes, key, content_type="application/zip")
    profile = profile_tabular_artifact(store, uri)
    return DirectUploadResponse(artifact_uri=uri, filename=filename, profile=profile)


@router.get("/download-archive")
def download_patched_archive(uri: str):
    from fastapi.responses import Response as _RawResp

    if not uri.startswith("s3://"):
        raise HTTPException(status_code=400, detail="Expected s3:// artifact URI.")
    store = ArtifactStore()
    raw = store.download_bytes(uri)
    fname = Path(uri.split("?", 1)[0]).name or "patched_repo.zip"
    return _RawResp(
        content=raw,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@router.get("/profile", response_model=DatasetProfile)
def get_dataset_profile(uri: str) -> DatasetProfile:
    return profile_tabular_artifact(ArtifactStore(), uri)
