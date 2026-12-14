from __future__ import annotations

import io
import zipfile
import numpy as np
import polars as pl


def build_fintech_relational_zip(*, n_labeled: int = 320, n_unlabeled: int = 40, seed: int = 42) -> bytes:
    """
    Builds a 4-table B2B FinTech relational snowflake database (.zip of CSVs):
      1. accounts.csv        (Root entity table: 320 labeled + 40 unlabeled tail accounts; base cols have near-zero standalone signal)
      2. orders.csv          (1-hop child: orders.account_id -> accounts.account_id; ~1,900 rows; equal total volume across classes)
      3. order_disputes.csv  (2-hop leaf:  order_disputes.order_id -> orders.order_id; NO account_id column! Nonlinear fraud/outage interaction)
      4. support_tickets.csv (1-hop child: support_tickets.account_id -> accounts.account_id; ~1,150 rows; nonlinear Sev-1 SLA x CSAT interaction)
    """
    rng = np.random.default_rng(seed)
    n_total = n_labeled + n_unlabeled

    account_ids = [f"ACC_{1000 + i}" for i in range(n_total)]
    plan_tiers = rng.choice(["starter", "growth", "enterprise"], size=n_total, p=[0.40, 0.40, 0.20]).tolist()
    industries = rng.choice(["saas", "logistics", "retail", "healthtech"], size=n_total).tolist()
    seat_counts = rng.integers(8, 240, size=n_total).tolist()
    tenure_days = rng.integers(60, 1100, size=n_total).tolist()

    # Ground-truth latent risk state (42% positive rate), deliberately independent of flat accounts.csv columns!
    true_risk = (rng.random(n_total) < 0.42).astype(int)

    order_rows: list[dict[str, object]] = []
    dispute_rows: list[dict[str, object]] = []
    ticket_rows: list[dict[str, object]] = []

    ord_counter = 50000
    dsp_counter = 90000
    tkt_counter = 70000

    for idx in range(n_total):
        acc_id = account_ids[idx]
        is_risky = bool(true_risk[idx] == 1)

        # Keep order count (5..7) & mean order amount (~$480) IDENTICAL between risky and healthy accounts
        # so naive SQL COUNT(orders) / AVG(amount) cannot cheat!
        n_orders = int(rng.integers(5, 8))
        toxic_order_slots = set(rng.choice(n_orders, size=min(2, n_orders), replace=False).tolist()) if is_risky else set()

        for o_slot in range(n_orders):
            ord_id = f"ORD_{ord_counter}"
            ord_counter += 1
            amt = round(float(np.clip(rng.normal(480.0, 115.0), 95.0, 980.0)), 2)

            if o_slot in toxic_order_slots:
                gateway = str(rng.choice(["virtual_card_intl", "wire_instant"], p=[0.75, 0.25]))
                cross_border = 1
                payment_retries = int(rng.integers(2, 6))
            else:
                gateway = str(rng.choice(["ach_direct", "corp_credit", "virtual_card_intl"], p=[0.45, 0.40, 0.15]))
                cross_border = int(rng.random() < 0.18)
                payment_retries = int(rng.choice([0, 0, 1, 2], p=[0.55, 0.25, 0.15, 0.05]))

            order_rows.append(
                {
                    "order_id": ord_id,
                    "account_id": acc_id,
                    "order_amount_usd": amt,
                    "payment_gateway": gateway,
                    "cross_border_flag": cross_border,
                    "payment_retries": payment_retries,
                }
            )

            # 2-Hop Leaf Table: order_disputes (linked ONLY to order_id, NOT account_id!)
            # Healthy accounts STILL file benign billing/tax disputes so raw dispute count overlaps,
            # while risky accounts file unresolved unauthorized/outage disputes on high-retry cross-border orders.
            if o_slot in toxic_order_slots and rng.random() < 0.88:
                dispute_rows.append(
                    {
                        "dispute_id": f"DSP_{dsp_counter}",
                        "order_id": ord_id,
                        "reason_code": str(rng.choice(["unauthorized_charge", "sla_outage_breach"], p=[0.6, 0.4])),
                        "disputed_pct": round(float(rng.uniform(0.75, 1.0)), 2),
                        "unresolved_days": int(rng.integers(12, 34)),
                        "evidence_rejected": int(rng.random() < 0.82),
                    }
                )
                dsp_counter += 1
            elif (not is_risky) and o_slot == 0 and rng.random() < 0.65:
                dispute_rows.append(
                    {
                        "dispute_id": f"DSP_{dsp_counter}",
                        "order_id": ord_id,
                        "reason_code": str(rng.choice(["duplicate_invoice", "tax_vat_adjustment"])),
                        "disputed_pct": round(float(rng.uniform(0.08, 0.35)), 2),
                        "unresolved_days": int(rng.integers(1, 5)),
                        "evidence_rejected": 0,
                    }
                )
                dsp_counter += 1

        # 1-Hop Sibling Table: support_tickets (same ticket volume 3..4 across both classes!)
        n_tickets = int(rng.integers(3, 5))
        for t_slot in range(n_tickets):
            tkt_id = f"TKT_{tkt_counter}"
            tkt_counter += 1
            if is_risky and t_slot < 2 and rng.random() < 0.85:
                severity = "sev1_critical"
                first_resp_mins = round(float(rng.uniform(95.0, 240.0)), 1)
                csat = int(rng.choice([1, 2], p=[0.65, 0.35]))
                reopened = 1
            else:
                severity = str(rng.choice(["sev3_howto", "sev2_config", "sev1_critical"], p=[0.55, 0.35, 0.10]))
                first_resp_mins = round(float(rng.uniform(6.0, 48.0)), 1)
                csat = int(rng.choice([4, 5, 3], p=[0.45, 0.45, 0.10]))
                reopened = int(rng.random() < 0.08)

            ticket_rows.append(
                {
                    "ticket_id": tkt_id,
                    "account_id": acc_id,
                    "severity": severity,
                    "first_response_mins": first_resp_mins,
                    "csat_score": csat,
                    "reopened_flag": reopened,
                }
            )

    # Inject small 4% label flip noise so probabilities are realistic rather than deterministic
    noisy_y = true_risk.copy()
    flip_mask = rng.random(n_total) < 0.04
    noisy_y[flip_mask] = 1 - noisy_y[flip_mask]

    target_col: list[int | None] = [
        int(noisy_y[i]) if i < n_labeled else None for i in range(n_total)
    ]

    accounts_df = pl.DataFrame(
        {
            "account_id": account_ids,
            "plan_tier": plan_tiers,
            "industry": industries,
            "seat_count": seat_counts,
            "tenure_days": tenure_days,
            "account_default": target_col,
        }
    )
    orders_df = pl.DataFrame(order_rows)
    disputes_df = pl.DataFrame(dispute_rows)
    tickets_df = pl.DataFrame(ticket_rows)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("accounts.csv", accounts_df.write_csv())
        zf.writestr("orders.csv", orders_df.write_csv())
        zf.writestr("order_disputes.csv", disputes_df.write_csv())
        zf.writestr("support_tickets.csv", tickets_df.write_csv())
    return buf.getvalue()
