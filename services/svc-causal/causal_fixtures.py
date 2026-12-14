from __future__ import annotations

import io
import numpy as np
import polars as pl


def build_confounded_promo_uplift_dataset(
    *,
    n_historical: int = 440,
    include_ground_truth: bool = False,
    seed: int = 42,
) -> pl.DataFrame:
    """
    Simulates a B2B Subscription Retention Promo dataset ($25 discount offer worth $250 per renewal)
    with strong observational confounding:
      - Account reps historically sent the $25 discount (`promo_discount_sent = 1`) mostly to struggling,
        low-engagement accounts, while healthy high-engagement accounts rarely got discounts and renewed at ~88%.
      - Consequently, raw observed renewal for discounted accounts is LOWER than untreated accounts
        (`naive_diff_in_means ≈ -0.14`), fooling spreadsheets and frontier LLMs into thinking discounts hurt!
      - True structural causal effect `tau(x)`:
          * Persuadables (price-sensitive mid-market): +0.36 to +0.46 lift (+$65..+$90 net profit after $25 cost)
          * Sure Things (high-engagement loyal accounts): ~+0.01 lift (wasting the $25 discount!)
          * Do-Not-Disturb (high-friction month-to-month accounts): -0.18 backfire when nudged about billing
          * Lost Causes (disengaged low-value accounts): ~+0.01 lift (below $25 offer break-even)
    """
    rng = np.random.default_rng(seed)
    n = n_historical

    engagement = rng.uniform(-2.0, 2.0, size=n)
    price_sensitivity = rng.uniform(-1.8, 1.8, size=n)
    tenure_months = np.clip(rng.normal(18.0, 8.0, size=n) + 4.5 * engagement, 1.0, 60.0)
    monthly_spend = np.round(
        np.clip(240.0 + 95.0 * engagement - 45.0 * price_sensitivity + rng.normal(0, 30, size=n), 60.0, 950.0),
        2,
    )
    support_calls = np.clip(np.rint(2.6 - 0.9 * engagement + rng.exponential(1.0, size=n)), 0, 14).astype(int)
    annoyance_flag = ((support_calls >= 5) & (price_sensitivity < -0.35)).astype(float)

    # Untreated baseline renewal probability Y(0)
    logit_y0 = 0.25 + 1.35 * engagement - 0.35 * price_sensitivity - 0.22 * support_calls + 0.02 * tenure_months
    p_y0 = np.clip(1.0 / (1.0 + np.exp(-logit_y0)), 0.04, 0.93)

    # True heterogeneous causal treatment effect tau(x) = P(Y(1)=1|X) - P(Y(0)=1|X)
    persuadable_bump = (
        0.44
        * (1.0 / (1.0 + np.exp(-2.5 * (price_sensitivity - 0.20))))
        * np.exp(-0.42 * (engagement ** 2))
    )
    backfire_drop = -0.22 * annoyance_flag
    raw_tau = persuadable_bump + backfire_drop + 0.015
    p_y1 = np.clip(p_y0 + raw_tau, 0.02, 0.98)
    true_tau = (p_y1 - p_y0).astype(np.float32)

    # Confounded assignment: reps heavily targeted low-engagement / high-support accounts!
    propensity_logit = -0.10 - 1.20 * engagement + 0.26 * support_calls + 0.18 * price_sensitivity
    propensity = np.clip(1.0 / (1.0 + np.exp(-propensity_logit)), 0.08, 0.92)
    treatment = rng.binomial(1, p=propensity, size=n).astype(int)

    p_obs = np.where(treatment == 1, p_y1, p_y0)
    renewed = rng.binomial(1, p=p_obs, size=n).astype(int)

    plan_tier = np.where(monthly_spend >= 360, "Enterprise", np.where(monthly_spend >= 200, "Growth", "Starter"))

    data: dict[str, object] = {
        "customer_id": [f"CUST_{1001 + i}" for i in range(n)],
        "plan_tier": plan_tier.tolist(),
        "tenure_months": np.round(tenure_months, 1).tolist(),
        "monthly_spend_usd": monthly_spend.tolist(),
        "engagement_index": np.round(engagement, 3).tolist(),
        "price_sensitivity_index": np.round(price_sensitivity, 3).tolist(),
        "support_calls_90d": support_calls.tolist(),
        "promo_discount_sent": treatment.tolist(),
        "renewed": renewed.tolist(),
    }
    if include_ground_truth:
        data["true_cate"] = np.round(true_tau, 4).tolist()
        data["true_y0"] = np.round(p_y0, 4).tolist()
    return pl.DataFrame(data)


def build_confounded_promo_uplift_csv(seed: int = 42) -> bytes:
    df = build_confounded_promo_uplift_dataset(n_historical=440, include_ground_truth=False, seed=seed)
    buf = io.StringIO()
    df.write_csv(buf)
    return buf.getvalue().encode("utf-8")
