from __future__ import annotations

import io
import zipfile

REPO_README_MD = """# Enterprise B2B Invoice & Volume-Tier Reconciler (`rev-recon-core`)

Internal finance library that reconciles multi-currency B2B subscription invoices:
1. Converts line amounts into USD (`src/currency.py`).
2. Applies exact inclusive volume-tier discounts (`src/tier_discounts.py`):
   - `seats >= 100` -> `20%` discount (`0.20`)
   - `seats >= 25`  -> `10%` discount (`0.10`)
   - `seats < 25`   -> `0%` discount (`0.00`)
   - Custom override dict must NEVER leak across separate customer invoice calls.
3. Computes discounted subtotal, applies credit memos (clamped at `$0.00` net subtotal, never negative, and effective discount rate must return `0.0` instead of crashing when gross is `0` or fully credited), and applies tax ONLY on the post-discount, post-credit net taxable amount (`src/invoice_reconciler.py`).
"""

SRC_CURRENCY_PY = '''from __future__ import annotations

FX_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "EUR": 1.08,
    "GBP": 1.27,
    "CLP": 0.00105,
}


def to_usd(amount: float, currency: str = "USD") -> float:
    code = (currency or "USD").strip().upper()
    if code not in FX_TO_USD:
        raise ValueError(f"Unsupported currency code: {code}")
    return round(float(amount) * FX_TO_USD[code], 4)
'''

# BUGS INTENTIONALLY PLANTED FOR GOLDEN BENCHMARK:
# 1) Mutable default dict `overrides: dict[str, float] = {}` mutates across calls when VIP promo is applied!
# 2) Strict `>` instead of inclusive `>=` on tier boundaries (`seats == 100` and `seats == 25` miss their tier!)
SRC_TIER_DISCOUNTS_PY = '''from __future__ import annotations


def resolve_volume_discount_rate(
    seats: int,
    account_tier: str = "standard",
    overrides: dict[str, float] = {},
) -> float:
    """Returns volume discount rate in [0.0, 1.0] for an invoice seat count."""
    if account_tier == "vip_promo":
        overrides["bonus"] = 0.05

    if seats > 100:
        base_rate = 0.20
    elif seats > 25:
        base_rate = 0.10
    else:
        base_rate = 0.00

    return min(0.50, round(base_rate + overrides.get("bonus", 0.0), 4))
'''

# BUGS INTENTIONALLY PLANTED FOR GOLDEN BENCHMARK:
# 3) Tax is mistakenly computed on `gross_usd` instead of `net_taxable_usd` (after volume discount & credit memo)!
# 4) `effective_reduction_rate` divides by `net_taxable_usd` instead of `gross_usd`, raising ZeroDivisionError when a credit memo zeroes out the invoice!
SRC_INVOICE_RECONCILER_PY = '''from __future__ import annotations

from dataclasses import dataclass
from src.currency import to_usd
from src.tier_discounts import resolve_volume_discount_rate


@dataclass
class ReconciledInvoice:
    invoice_id: str
    gross_usd: float
    discount_usd: float
    net_taxable_usd: float
    tax_usd: float
    total_due_usd: float
    effective_reduction_rate: float


def reconcile_invoice(
    invoice_id: str,
    seats: int,
    unit_price: float,
    *,
    currency: str = "USD",
    account_tier: str = "standard",
    credit_memo_usd: float = 0.0,
    tax_rate: float = 0.19,
) -> ReconciledInvoice:
    gross_usd = round(seats * to_usd(unit_price, currency), 2)
    disc_rate = resolve_volume_discount_rate(seats=seats, account_tier=account_tier)
    discount_usd = round(gross_usd * disc_rate, 2)

    net_taxable_usd = max(0.0, round(gross_usd - discount_usd - credit_memo_usd, 2))
    tax_usd = round(gross_usd * tax_rate, 2)
    total_due_usd = round(net_taxable_usd + tax_usd, 2)

    effective_reduction_rate = round((gross_usd - net_taxable_usd) / net_taxable_usd, 4)

    return ReconciledInvoice(
        invoice_id=invoice_id,
        gross_usd=gross_usd,
        discount_usd=discount_usd,
        net_taxable_usd=net_taxable_usd,
        tax_usd=tax_usd,
        total_due_usd=total_due_usd,
        effective_reduction_rate=effective_reduction_rate,
    )
'''

TESTS_RECONCILER_PY = '''from __future__ import annotations

from src.invoice_reconciler import reconcile_invoice


def test_small_order_no_discount() -> None:
    inv = reconcile_invoice("INV-01", seats=10, unit_price=50.0, currency="USD", tax_rate=0.10)
    assert inv.gross_usd == 500.00
    assert inv.discount_usd == 0.00
    assert inv.net_taxable_usd == 500.00
    assert inv.tax_usd == 50.00
    assert inv.total_due_usd == 550.00


def test_exact_boundary_25_and_100_seats_and_post_discount_tax() -> None:
    inv25 = reconcile_invoice("INV-25", seats=25, unit_price=100.0, tax_rate=0.19)
    assert inv25.discount_usd == 250.00
    assert inv25.net_taxable_usd == 2250.00
    assert inv25.tax_usd == 427.50
    assert inv25.total_due_usd == 2677.50

    inv100 = reconcile_invoice("INV-100", seats=100, unit_price=40.0, tax_rate=0.10)
    assert inv100.discount_usd == 800.00
    assert inv100.net_taxable_usd == 3200.00
    assert inv100.tax_usd == 320.00


def test_vip_promo_does_not_leak_bonus_to_subsequent_standard_customer() -> None:
    vip = reconcile_invoice("INV-VIP", seats=10, unit_price=100.0, account_tier="vip_promo", tax_rate=0.0)
    assert vip.discount_usd == 50.00

    std_after = reconcile_invoice("INV-STD", seats=10, unit_price=100.0, account_tier="standard", tax_rate=0.0)
    assert std_after.discount_usd == 0.00


def test_full_credit_memo_zeroes_invoice_without_zero_division() -> None:
    credited = reconcile_invoice(
        "INV-CRED",
        seats=10,
        unit_price=50.0,
        credit_memo_usd=600.0,
        tax_rate=0.19,
    )
    assert credited.net_taxable_usd == 0.00
    assert credited.tax_usd == 0.00
    assert credited.total_due_usd == 0.00
    assert credited.effective_reduction_rate == 1.0
'''


def build_sample_buggy_repo_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("README.md", REPO_README_MD.encode("utf-8"))
        zf.writestr("src/__init__.py", b"")
        zf.writestr("src/currency.py", SRC_CURRENCY_PY.encode("utf-8"))
        zf.writestr("src/tier_discounts.py", SRC_TIER_DISCOUNTS_PY.encode("utf-8"))
        zf.writestr("src/invoice_reconciler.py", SRC_INVOICE_RECONCILER_PY.encode("utf-8"))
        zf.writestr("tests/test_reconciler.py", TESTS_RECONCILER_PY.encode("utf-8"))
    return buf.getvalue()
