from __future__ import annotations

from datetime import date, timedelta
import io

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def build_messy_invoice_and_demand_pdf() -> bytes:
    """Generates a 2-page PDF with prose, a $-formatted invoice table (Page 1), and a 30-row SKU demand schedule (Page 2)."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=LETTER, topMargin=28, bottomMargin=28)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("ACME ROASTERY SUPPLY — Q4 INVOICE & SHIPMENT LEDGER", styles["Title"]),
        Paragraph(
            "Confidential wholesale billing statement and verified daily unit dispatch schedule. "
            "Currency values include USD formatting and thousand separators.",
            styles["Normal"],
        ),
        Spacer(1, 12),
        Paragraph("1. Wholesale Invoice Line Summary", styles["Heading2"]),
        Spacer(1, 6),
    ]

    invoice_rows = [
        ["Line Code", "SKU", "Category", "Cases Shipped", "Unit Price ($)", "Line Total ($)"],
        ["INV-01", "SKU_ARABICA_1KG", "Whole Bean", "120", "$18.50", "$2,220.00"],
        ["INV-02", "SKU_ESPRESSO_PODS", "Capsules", "340", "$12.00", "$4,080.00"],
        ["INV-03", "SKU_COLD_BREW_PACK", "Ready-To-Drink", "95", "$24.00", "$2,280.00"],
    ]
    t1 = Table(invoice_rows, hAlign="LEFT")
    t1.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#64748b")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend([t1, PageBreak()])

    story.extend(
        [
            Paragraph("2. Verified Daily SKU Demand Log (30-Day Telemetry)", styles["Heading2"]),
            Paragraph(
                "Daily fulfilled unit demand extracted from regional warehouse scanners for downstream forecasting.",
                styles["Normal"],
            ),
            Spacer(1, 6),
        ]
    )

    demand_rows = [["Date", "SKU", "Demand", "Promo Active", "Net Revenue ($)"]]
    start_dt = date(2026, 11, 1)
    for idx in range(30):
        d_iso = (start_dt + timedelta(days=idx)).isoformat()
        promo = "1" if (idx % 7 in {5, 6}) else "0"
        units = 150 + idx * 3 + (28 if promo == "1" else 0)
        rev = units * 18.5
        demand_rows.append([d_iso, "SKU_ARABICA_1KG", f"{units:,}", promo, f"${rev:,.2f}"])

    t2 = Table(demand_rows, hAlign="LEFT", repeatRows=1)
    t2.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#94a3b8")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("LEADING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ]
        )
    )
    story.append(t2)

    doc.build(story)
    return buf.getvalue()
