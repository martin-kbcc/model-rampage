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

PROFILABLE_EXTS = (".csv", ".parquet", ".pdf", ".docx", ".pptx", ".html", ".htm", ".png", ".jpg", ".jpeg")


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


@router.get("/profile", response_model=DatasetProfile)
def get_dataset_profile(uri: str) -> DatasetProfile:
    return profile_tabular_artifact(ArtifactStore(), uri)
