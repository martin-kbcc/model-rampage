from __future__ import annotations

import inspect
import io
from pathlib import Path
import time
from typing import Any

from causalpfn import ATEEstimator, CATEEstimator
import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import torch

from rampage_contracts import (
    ArtifactStore,
    CausalCustomerItem,
    CausalSegmentBreakdown,
    CausalUpliftSummary,
    PredictRequest,
    PredictResponse,
    ValidateRequest,
    ValidateResponse,
    ValidationIssue,
)

SUPPORTED_EXTENSIONS = {".csv", ".parquet"}

TREATMENT_KEYWORDS = (
    "promo_discount_sent",
    "promo_sent",
    "discount_sent",
    "offer_sent",
    "coupon_sent",
    "campaign_sent",
    "treatment",
    "treated",
    "intervention",
    "promo",
    "discount",
)
OUTCOME_KEYWORDS = (
    "renewed",
    "converted",
    "retained",
    "purchased",
    "outcome",
    "responded",
    "revenue_after",
    "spend_after",
    "conversion",
    "target",
)
ID_KEYWORDS = (
    "customer_id",
    "account_id",
    "lead_id",
    "user_id",
    "member_id",
    "patient_id",
    "entity_id",
    "store_id",
    "id",
)


def _ext_from_uri(uri: str) -> str:
    return Path(uri.split("?", 1)[0]).suffix.lower()


def _load_table(raw: bytes, ext: str) -> pl.DataFrame:
    if ext == ".parquet":
        return pl.read_parquet(io.BytesIO(raw))
    return pl.read_csv(io.BytesIO(raw), infer_schema_length=5000)


def _match_col(cols: list[str], explicit: str | None, keywords: tuple[str, ...]) -> str | None:
    if explicit and explicit in cols:
        return explicit
    low_map = {c.lower(): c for c in cols}
    if explicit and explicit.lower() in low_map:
        return low_map[explicit.lower()]
    for kw in keywords:
        for c in cols:
            if kw == c.lower():
                return c
    for kw in keywords:
        for c in cols:
            if kw in c.lower():
                return c
    return None


def _is_binary_like(s: pl.Series) -> bool:
    non_null = s.drop_nulls()
    return non_null.len() >= 10 and non_null.n_unique() == 2


def _coerce_binary_treatment(s: pl.Series) -> np.ndarray:
    """Maps 0/1, True/False, Yes/No, Treated/Control into float32 {0.0, 1.0} (NaN where null)."""
    positive_tokens = {"1", "1.0", "true", "t", "yes", "y", "treated", "promo", "discount", "offer", "variant", "b"}
    negative_tokens = {"0", "0.0", "false", "f", "no", "n", "control", "none", "untreated", "a"}
    vals = s.to_list()
    out = np.full(len(vals), np.nan, dtype=np.float32)

    non_null_strs = sorted({str(v).strip().lower() for v in vals if v is not None and str(v).strip() != ""})
    fallback_pos = non_null_strs[-1] if len(non_null_strs) == 2 else "1"

    for i, v in enumerate(vals):
        if v is None:
            continue
        sv = str(v).strip().lower()
        if not sv:
            continue
        if sv in positive_tokens:
            out[i] = 1.0
        elif sv in negative_tokens:
            out[i] = 0.0
        else:
            out[i] = 1.0 if sv == fallback_pos else 0.0
    return out


def _coerce_outcome(s: pl.Series) -> tuple[np.ndarray, str]:
    """Coerces outcome series into float32 numpy array (NaN where null) and detects `'binary'` vs `'continuous'`."""
    if s.dtype.is_numeric():
        arr = s.cast(pl.Float64, strict=False).to_numpy().astype(np.float32)
        finite = arr[np.isfinite(arr)]
        uniq = np.unique(finite)
        kind = "binary" if (len(uniq) <= 2 and set(np.round(uniq, 4).tolist()).issubset({0.0, 1.0})) else "continuous"
        return arr, kind
    arr_bin = _coerce_binary_treatment(s)
    return arr_bin, "binary"


def _discover_causal_columns(df: pl.DataFrame, params: dict[str, Any]) -> dict[str, Any]:
    cols = list(df.columns)
    id_col = _match_col(cols, params.get("id_column"), ID_KEYWORDS)

    cand_t = [c for c in cols if c != id_col and _is_binary_like(df[c])]
    t_col = _match_col(cand_t or [c for c in cols if c != id_col], params.get("treatment_column"), TREATMENT_KEYWORDS)
    if t_col is None and cand_t:
        t_col = cand_t[-1]

    rem_for_y = [c for c in cols if c not in {id_col, t_col}]
    y_col = _match_col(rem_for_y, params.get("outcome_column"), OUTCOME_KEYWORDS)
    if y_col is None and rem_for_y:
        y_col = rem_for_y[-1]

    leak_tokens = ("true_cate", "true_y0", "true_y1", "post_", "after_treatment")
    feature_cols: list[str] = []
    for c in cols:
        if c in {id_col, t_col, y_col}:
            continue
        if any(lt in c.lower() for lt in leak_tokens):
            continue
        # Skip high-cardinality free-text or secondary ID columns
        if not df.schema[c].is_numeric() and df[c].drop_nulls().n_unique() > max(16, int(0.45 * df.height)):
            continue
        feature_cols.append(c)

    return {
        "id_col": id_col,
        "treatment_col": t_col,
        "outcome_col": y_col,
        "feature_cols": feature_cols,
    }


def _encode_covariate_matrix(df: pl.DataFrame, feature_cols: list[str]) -> tuple[np.ndarray, list[str]]:
    """Encodes numeric + low-cardinality categorical covariates into standardized float32 `(N, D)` matrix."""
    arrays: list[np.ndarray] = []
    encoded_names: list[str] = []

    for col in feature_cols:
        s = df[col]
        if s.dtype.is_numeric():
            med = float(s.median() or 0.0)
            arr = s.cast(pl.Float64, strict=False).fill_null(med).to_numpy().astype(np.float32)
            arr = np.nan_to_num(arr, nan=med)
            arrays.append(arr[:, None])
            encoded_names.append(col)
        else:
            s_str = s.cast(pl.String).fill_null("__MISSING__")
            top_vals = (
                s_str.value_counts()
                .sort("count", descending=True)
                .head(6)[col]
                .to_list()
            )
            for tv in top_vals[:-1] if len(top_vals) > 1 else top_vals:
                indicator = (s_str == tv).cast(pl.Float32).to_numpy()[:, None]
                arrays.append(indicator)
                encoded_names.append(f"{col}={tv}")

    if not arrays:
        raise ValueError("No usable pre-treatment customer/entity feature columns found.")

    raw_x = np.hstack(arrays).astype(np.float32)
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(raw_x).astype(np.float32)
    return x_scaled, encoded_names


def _make_cate_estimator(device: torch.device) -> CATEEstimator:
    init_params = inspect.signature(CATEEstimator.__init__).parameters
    kwargs: dict[str, Any] = {"device": device}
    if "verbose" in init_params:
        kwargs["verbose"] = False
    if "calibrate" in init_params:
        kwargs["calibrate"] = True
    return CATEEstimator(**kwargs)


def _predict_cate_with_ci(
    est: CATEEstimator,
    x_train: np.ndarray,
    t_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Runs CausalPFN `estimate_cate(x_eval)` and attempts native `estimate_cate_CI` for 90% intervals,
    with local k-NN epistemic residual dispersion fallback so `ci_low <= cate <= ci_high` always holds.
    """
    cate_hat = np.asarray(est.estimate_cate(x_eval), dtype=np.float32).reshape(-1)

    if hasattr(est, "estimate_cate_CI"):
        try:
            ci_fn = getattr(est, "estimate_cate_CI")
            ci_sig = inspect.signature(ci_fn).parameters
            ci_kwargs: dict[str, Any] = {}
            if "alpha" in ci_sig:
                ci_kwargs["alpha"] = 0.10
            ci_out = ci_fn(x_eval, **ci_kwargs)
            if isinstance(ci_out, tuple) and len(ci_out) == 2:
                lo = np.asarray(ci_out[0], dtype=np.float32).reshape(-1)
                hi = np.asarray(ci_out[1], dtype=np.float32).reshape(-1)
                if lo.shape == cate_hat.shape and hi.shape == cate_hat.shape:
                    return cate_hat, np.minimum(lo, cate_hat), np.maximum(hi, cate_hat)
            elif isinstance(ci_out, tuple) and len(ci_out) == 3:
                lo = np.asarray(ci_out[1], dtype=np.float32).reshape(-1)
                hi = np.asarray(ci_out[2], dtype=np.float32).reshape(-1)
                if lo.shape == cate_hat.shape and hi.shape == cate_hat.shape:
                    return cate_hat, np.minimum(lo, cate_hat), np.maximum(hi, cate_hat)
            elif isinstance(ci_out, np.ndarray) and ci_out.ndim == 2 and ci_out.shape[1] == 2:
                lo = ci_out[:, 0].astype(np.float32)
                hi = ci_out[:, 1].astype(np.float32)
                return cate_hat, np.minimum(lo, cate_hat), np.maximum(hi, cate_hat)
        except Exception:
            pass

    # Local covariate-density standard error fallback (wider CI where treated/control overlap is sparse)
    k_n = min(20, max(3, int(np.sum(t_train == 1)), int(np.sum(t_train == 0))))
    nn_t = NearestNeighbors(n_neighbors=k_n).fit(x_train[t_train == 1])
    nn_c = NearestNeighbors(n_neighbors=k_n).fit(x_train[t_train == 0])
    dist_t, idx_t = nn_t.kneighbors(x_eval)
    dist_c, idx_c = nn_c.kneighbors(x_eval)
    y_t_var = np.var(y_train[t_train == 1][idx_t], axis=1)
    y_c_var = np.var(y_train[t_train == 0][idx_c], axis=1)
    overlap_penalty = 1.0 + 0.15 * (dist_t.mean(axis=1) + dist_c.mean(axis=1))
    se = np.sqrt((y_t_var + y_c_var) / float(k_n) + 1e-4) * overlap_penalty
    half_w = (1.645 * se).astype(np.float32)
    return cate_hat, (cate_hat - half_w), (cate_hat + half_w)


def validate_causal_input(store: ArtifactStore, req: ValidateRequest) -> ValidateResponse:
    ext = _ext_from_uri(req.input_uri)
    if ext not in SUPPORTED_EXTENSIONS:
        return ValidateResponse(
            valid=False,
            issues=[
                ValidationIssue(
                    severity="error",
                    code="UNSUPPORTED_CAUSAL_FORMAT",
                    message=f"Extension '{ext}' is not supported. Expected CSV or Parquet.",
                )
            ],
        )
    try:
        df = _load_table(store.download_bytes(req.input_uri), ext)
        cmap = _discover_causal_columns(df, {})
    except Exception as exc:
        return ValidateResponse(
            valid=False,
            issues=[ValidationIssue(severity="error", code="CAUSAL_PARSE_ERROR", message=str(exc))],
        )

    if not cmap["treatment_col"] or not cmap["outcome_col"] or not cmap["feature_cols"]:
        return ValidateResponse(
            valid=False,
            issues=[
                ValidationIssue(
                    severity="error",
                    code="MISSING_CAUSAL_COLUMNS",
                    message="Dataset requires a binary treatment/intervention column, an outcome column, and at least 1 pre-treatment feature column.",
                )
            ],
        )
    return ValidateResponse(
        valid=True,
        inferred_schema={
            "treatment_column": str(cmap["treatment_col"]),
            "outcome_column": str(cmap["outcome_col"]),
            "feature_count": str(len(cmap["feature_cols"])),
        },
        row_count=df.height,
        issues=[],
    )


def run_causal_uplift(store: ArtifactStore, req: PredictRequest) -> PredictResponse:
    t0 = time.perf_counter()
    try:
        ext = _ext_from_uri(req.input_uri)
        df = _load_table(store.download_bytes(req.input_uri), ext)
        params = req.parameters or {}
        warnings: list[str] = []

        cmap = _discover_causal_columns(df, params)
        t_col = cmap["treatment_col"]
        y_col = cmap["outcome_col"]
        id_col = cmap["id_col"]
        feat_cols = cmap["feature_cols"]
        if not t_col or not y_col or not feat_cols:
            raise ValueError("Could not identify binary treatment column, outcome column, and pre-treatment covariates.")

        entity_ids = (
            [str(v) for v in df[id_col].to_list()]
            if id_col
            else [f"ROW_{i + 1}" for i in range(df.height)]
        )
        t_all = _coerce_binary_treatment(df[t_col])
        y_all, outcome_kind = _coerce_outcome(df[y_col])
        x_all, encoded_names = _encode_covariate_matrix(df, feat_cols)

        hist_mask = np.isfinite(t_all) & np.isfinite(y_all)
        new_mask = ~hist_mask
        n_hist = int(np.sum(hist_mask))
        if n_hist < 24:
            raise ValueError(f"CausalPFN requires at least 24 historical rows with observed treatment and outcome (found {n_hist}).")

        x_hist = x_all[hist_mask]
        t_hist = t_all[hist_mask]
        y_hist = y_all[hist_mask]

        n_treated = int(np.sum(t_hist == 1.0))
        n_control = int(np.sum(t_hist == 0.0))
        if n_treated < 6 or n_control < 6:
            raise ValueError(
                f"Both Treated ({n_treated}) and Control ({n_control}) groups need at least 6 historical examples."
            )

        # Business unit economics: value per +1 outcome unit vs cost of delivering the treatment/promo
        default_val = 250.0 if outcome_kind == "binary" else 1.0
        default_cost = 25.0 if outcome_kind == "binary" else round(float(np.std(y_hist)) * 0.15, 2)
        value_per_unit = float(
            params.get("value_per_outcome_unit")
            if params.get("value_per_outcome_unit") is not None
            else default_val
        )
        cost_per_treatment = float(
            params.get("treatment_cost_per_unit")
            if params.get("treatment_cost_per_unit") is not None
            else default_cost
        )

        use_cuda = req.hardware_bracket != "cpu" and torch.cuda.is_available()
        device = torch.device("cuda:0" if use_cuda else "cpu")

        # 1. Population Average Treatment Effect (ATE) via CausalPFN ATEEstimator vs Naive Difference in Means
        naive_diff = float(np.mean(y_hist[t_hist == 1.0]) - np.mean(y_hist[t_hist == 0.0]))

        max_ctx = min(n_hist, 5000)
        if n_hist > max_ctx:
            rng_sub = np.random.default_rng(42)
            sub_idx = rng_sub.choice(n_hist, size=max_ctx, replace=False)
            xh_ctx, th_ctx, yh_ctx = x_hist[sub_idx], t_hist[sub_idx], y_hist[sub_idx]
        else:
            xh_ctx, th_ctx, yh_ctx = x_hist, t_hist, y_hist

        ate_init = inspect.signature(ATEEstimator.__init__).parameters
        ate_kw: dict[str, Any] = {"device": device}
        if "verbose" in ate_init:
            ate_kw["verbose"] = False
        ate_est = ATEEstimator(**ate_kw)
        ate_est.fit(xh_ctx, th_ctx, yh_ctx)
        ate_hat = float(ate_est.estimate_ate())

        # 2. Individual CATE Estimation:
        #    - If bottom rows are unlabeled new customers (`new_mask.any()`), fit full historical context and score them!
        #    - Otherwise, run 2-fold honest cross-fitted CausalPFN over all historical rows so every row gets an out-of-fold CATE!
        if bool(np.any(new_mask)):
            target_indices = np.where(new_mask)[0]
            x_target = x_all[target_indices]
            cate_est = _make_cate_estimator(device)
            cate_est.fit(xh_ctx, th_ctx, yh_ctx)
            cate_scores, ci_low, ci_high = _predict_cate_with_ci(cate_est, xh_ctx, th_ctx, yh_ctx, x_target)

            # Untreated baseline Y(0) estimator
            ctrl_mask = th_ctx == 0.0
            if outcome_kind == "binary":
                y0_model = HistGradientBoostingClassifier(max_iter=80, max_depth=4, random_state=42)
                y0_model.fit(xh_ctx[ctrl_mask], yh_ctx[ctrl_mask].astype(int))
                base_y0 = y0_model.predict_proba(x_target)[:, 1].astype(np.float32)
            else:
                y0_model = HistGradientBoostingRegressor(max_iter=80, max_depth=4, random_state=42)
                y0_model.fit(xh_ctx[ctrl_mask], yh_ctx[ctrl_mask])
                base_y0 = y0_model.predict(x_target).astype(np.float32)
        else:
            target_indices = np.where(hist_mask)[0]
            cate_scores = np.zeros(n_hist, dtype=np.float32)
            ci_low = np.zeros(n_hist, dtype=np.float32)
            ci_high = np.zeros(n_hist, dtype=np.float32)
            base_y0 = np.zeros(n_hist, dtype=np.float32)

            if outcome_kind == "binary":
                strata = (t_hist.astype(int) * 2) + y_hist.astype(int)
                splitter = StratifiedKFold(n_splits=2, shuffle=True, random_state=42).split(x_hist, strata)
            else:
                splitter = KFold(n_splits=2, shuffle=True, random_state=42).split(x_hist)

            for tr_idx, va_idx in splitter:
                est_fold = _make_cate_estimator(device)
                est_fold.fit(x_hist[tr_idx], t_hist[tr_idx], y_hist[tr_idx])
                c_f, lo_f, hi_f = _predict_cate_with_ci(
                    est_fold,
                    x_hist[tr_idx],
                    t_hist[tr_idx],
                    y_hist[tr_idx],
                    x_hist[va_idx],
                )
                cate_scores[va_idx] = c_f
                ci_low[va_idx] = lo_f
                ci_high[va_idx] = hi_f

                ctrl_f = t_hist[tr_idx] == 0.0
                if outcome_kind == "binary":
                    m0 = HistGradientBoostingClassifier(max_iter=80, max_depth=4, random_state=42)
                    m0.fit(x_hist[tr_idx][ctrl_f], y_hist[tr_idx][ctrl_f].astype(int))
                    base_y0[va_idx] = m0.predict_proba(x_hist[va_idx])[:, 1].astype(np.float32)
                else:
                    m0 = HistGradientBoostingRegressor(max_iter=80, max_depth=4, random_state=42)
                    m0.fit(x_hist[tr_idx][ctrl_f], y_hist[tr_idx][ctrl_f])
                    base_y0[va_idx] = m0.predict(x_hist[va_idx]).astype(np.float32)

        if outcome_kind == "binary":
            cate_scores = np.clip(cate_scores, -0.99, 0.99)
            ci_low = np.clip(ci_low, -1.0, 1.0)
            ci_high = np.clip(ci_high, -1.0, 1.0)
            treated_y1 = np.clip(base_y0 + cate_scores, 0.0, 1.0)
        else:
            treated_y1 = base_y0 + cate_scores

        # 3. Classify Every Scored Customer Into the 4 Actionable Uplift Quadrants
        net_profit_lift = (cate_scores * value_per_unit) - cost_per_treatment
        y0_high_cutoff = max(0.55, float(np.quantile(base_y0, 0.60))) if outcome_kind == "binary" else float(np.quantile(base_y0, 0.60))
        backfire_thresh = -0.03 if outcome_kind == "binary" else (-0.05 * max(float(np.std(y_hist)), 1e-4))

        SEG_PERSUADABLE = "Persuadables (Target Now)"
        SEG_SURE_THING = "Sure Things (Save Budget)"
        SEG_LOST_CAUSE = "Lost Causes (Skip Offer)"
        SEG_DND = "Do-Not-Disturb (Backfire Risk)"

        ACTION_MAP = {
            SEG_PERSUADABLE: "Send Offer / Intervene",
            SEG_SURE_THING: "Hold Offer (Wins Naturally)",
            SEG_LOST_CAUSE: "Skip (Below Cost Break-Even)",
            SEG_DND: "Do Not Contact (Negative Effect)",
        }

        segments_assigned: list[str] = []
        for u_val, y0_val, net_val in zip(cate_scores.tolist(), base_y0.tolist(), net_profit_lift.tolist()):
            if net_val > 0.0:
                segments_assigned.append(SEG_PERSUADABLE)
            elif u_val <= backfire_thresh:
                segments_assigned.append(SEG_DND)
            elif y0_val >= y0_high_cutoff:
                segments_assigned.append(SEG_SURE_THING)
            else:
                segments_assigned.append(SEG_LOST_CAUSE)

        # 4. Compute Cumulative Profit Targeting Policy Curve (0%..100% Targeted Ranked by CATE)
        n_scored = len(cate_scores)
        rank_order = np.argsort(-cate_scores)
        sorted_net = net_profit_lift[rank_order]
        treat_all_net = round(float(np.sum(net_profit_lift)), 2)
        optimal_net = round(float(np.sum(net_profit_lift[net_profit_lift > 0.0])), 2)
        savings_vs_all = round(optimal_net - treat_all_net, 2)

        persuadables_n = sum(1 for s in segments_assigned if s == SEG_PERSUADABLE)
        sure_things_n = sum(1 for s in segments_assigned if s == SEG_SURE_THING)
        lost_causes_n = sum(1 for s in segments_assigned if s == SEG_LOST_CAUSE)
        dnd_n = sum(1 for s in segments_assigned if s == SEG_DND)
        budget_saved_pct = round((1.0 - (persuadables_n / float(max(1, n_scored)))) * 100.0, 1)

        policy_curve: list[dict[str, float]] = [{"targeted_pct": 0.0, "causal_policy_profit": 0.0, "random_policy_profit": 0.0}]
        qini_areas: list[float] = []
        for dec in range(1, 11):
            k = max(1, int(round((dec / 10.0) * n_scored)))
            c_prof = round(float(np.sum(sorted_net[:k])), 2)
            r_prof = round((dec / 10.0) * treat_all_net, 2)
            policy_curve.append(
                {
                    "targeted_pct": round(dec * 10.0, 0),
                    "causal_policy_profit": c_prof,
                    "random_policy_profit": r_prof,
                }
            )
            qini_areas.append(c_prof - r_prof)
        qini_auc = round(float(np.mean(qini_areas)) / max(abs(optimal_net), 1.0), 4)

        # Top heterogeneity drivers (absolute Pearson correlation between each feature & CATE)
        x_scored = x_all[target_indices]
        uplift_drivers: list[dict[str, Any]] = []
        for fi, fname in enumerate(encoded_names):
            col_vec = x_scored[:, fi]
            if float(np.std(col_vec)) < 1e-7 or float(np.std(cate_scores)) < 1e-7:
                corr = 0.0
            else:
                corr = float(np.corrcoef(col_vec, cate_scores)[0, 1])
            uplift_drivers.append(
                {
                    "feature": fname,
                    "correlation_with_uplift": round(corr, 3),
                    "abs_importance": round(abs(corr), 3),
                }
            )
        uplift_drivers.sort(key=lambda d: d["abs_importance"], reverse=True)

        # Segment summary breakdown
        seg_order = [SEG_PERSUADABLE, SEG_SURE_THING, SEG_LOST_CAUSE, SEG_DND]
        segment_models: list[CausalSegmentBreakdown] = []
        for s_name in seg_order:
            idxs = [i for i, s in enumerate(segments_assigned) if s == s_name]
            cnt = len(idxs)
            segment_models.append(
                CausalSegmentBreakdown(
                    segment=s_name,
                    count=cnt,
                    share_pct=round((cnt / float(max(1, n_scored))) * 100.0, 1),
                    mean_uplift=round(float(np.mean(cate_scores[idxs])) if cnt else 0.0, 4),
                    mean_baseline_outcome=round(float(np.mean(base_y0[idxs])) if cnt else 0.0, 4),
                    net_profit_impact=round(float(np.sum(net_profit_lift[idxs])) if cnt else 0.0, 2),
                    recommended_action=ACTION_MAP[s_name],
                )
            )

        # Build output Parquet (`causal_uplift.parquet`) & Customer Items
        parquet_rows: list[dict[str, Any]] = []
        customer_items: list[CausalCustomerItem] = []
        for pos, row_idx in enumerate(target_indices.tolist()):
            eid = entity_ids[row_idx]
            seg = segments_assigned[pos]
            act = ACTION_MAP[seg]
            b0 = round(float(base_y0[pos]), 4)
            t1 = round(float(treated_y1[pos]), 4)
            u_v = round(float(cate_scores[pos]), 4)
            lo_v = round(float(ci_low[pos]), 4)
            hi_v = round(float(ci_high[pos]), 4)
            np_v = round(float(net_profit_lift[pos]), 2)

            parquet_rows.append(
                {
                    "entity_id": eid,
                    "uplift_segment": seg,
                    "recommended_action": act,
                    "should_treat": int(seg == SEG_PERSUADABLE),
                    "baseline_control_outcome": b0,
                    "treated_expected_outcome": t1,
                    "cate_uplift": u_v,
                    "cate_ci_low": lo_v,
                    "cate_ci_high": hi_v,
                    "unit_cost": cost_per_treatment,
                    "unit_profit": round(u_v * value_per_unit, 2),
                    "expected_net_profit_lift": np_v,
                }
            )
            customer_items.append(
                CausalCustomerItem(
                    entity_id=eid,
                    uplift_segment=seg,
                    recommended_action=act,
                    baseline_control_outcome=b0,
                    treated_expected_outcome=t1,
                    cate_uplift=u_v,
                    cate_ci_low=lo_v,
                    cate_ci_high=hi_v,
                    expected_net_profit_lift=np_v,
                )
            )

        parquet_rows.sort(key=lambda r: r["expected_net_profit_lift"], reverse=True)
        customer_items.sort(key=lambda c: c.expected_net_profit_lift, reverse=True)

        prefix = req.output_prefix.strip("/")
        pq_df = pl.DataFrame(parquet_rows)
        pq_buf = io.BytesIO()
        pq_df.write_parquet(pq_buf)
        pq_uri = store.upload_bytes(
            pq_buf.getvalue(),
            f"{prefix}/causal_uplift.parquet",
            content_type="application/octet-stream",
        )

        # Detect whether naive observed difference had the opposite sign or >35% confounding distortion vs CausalPFN ATE
        confounding_detected = bool(
            (naive_diff * ate_hat < 0 and abs(ate_hat - naive_diff) >= 0.04)
            or abs(ate_hat - naive_diff) >= 0.10 * max(1.0, float(np.std(y_hist)))
        )
        treated_rate = round((n_treated / float(n_hist)) * 100.0, 1)
        model_label = "CausalPFN (In-Context Amortized Transformer)"

        canvas_uri = store.put_json(
            {
                "chart_type": "causal_uplift",
                "model_used": model_label,
                "treatment_column": t_col,
                "outcome_column": y_col,
                "outcome_kind": outcome_kind,
                "historical_rows_used": n_hist,
                "rows_scored": n_scored,
                "treated_rate_pct": treated_rate,
                "ate_estimate": round(ate_hat, 4),
                "naive_diff_in_means": round(naive_diff, 4),
                "confounding_bias_detected": confounding_detected,
                "value_per_outcome_unit": value_per_unit,
                "treatment_cost_per_unit": cost_per_treatment,
                "persuadables_count": persuadables_n,
                "sure_things_count": sure_things_n,
                "lost_causes_count": lost_causes_n,
                "do_not_disturb_count": dnd_n,
                "optimal_policy_net_gain": optimal_net,
                "treat_all_net_gain": treat_all_net,
                "savings_vs_treat_all": savings_vs_all,
                "budget_saved_pct": budget_saved_pct,
                "qini_auc_score": qini_auc,
                "uplift_parquet_uri": pq_uri,
                "segments": [s.model_dump() for s in segment_models],
                "y0_high_cutoff": round(float(y0_high_cutoff), 6),
                "backfire_thresh": round(float(backfire_thresh), 6),
                "sim_points": [
                    [round(float(u), 5), round(float(b), 5)]
                    for u, b in (
                        zip(cate_scores.tolist(), base_y0.tolist())
                        if n_scored <= 5000
                        else [
                            (cate_scores[i], base_y0[i])
                            for i in np.linspace(0, n_scored - 1, 5000, dtype=int).tolist()
                        ]
                    )
                ],
                "policy_curve": policy_curve,
                "uplift_drivers": uplift_drivers[:8],
                "customers": [c.model_dump() for c in customer_items[:2000]],
            },
            f"{prefix}/canvas.json",
        )

        summary = CausalUpliftSummary(
            model_used=model_label,
            treatment_column=t_col,
            outcome_column=y_col,
            outcome_kind="binary" if outcome_kind == "binary" else "continuous",
            historical_rows_used=n_hist,
            rows_scored=n_scored,
            treated_rate_pct=treated_rate,
            ate_estimate=round(ate_hat, 4),
            naive_diff_in_means=round(naive_diff, 4),
            confounding_bias_detected=confounding_detected,
            value_per_outcome_unit=value_per_unit,
            treatment_cost_per_unit=cost_per_treatment,
            persuadables_count=persuadables_n,
            sure_things_count=sure_things_n,
            lost_causes_count=lost_causes_n,
            do_not_disturb_count=dnd_n,
            optimal_policy_net_gain=optimal_net,
            treat_all_net_gain=treat_all_net,
            savings_vs_treat_all=savings_vs_all,
            budget_saved_pct=budget_saved_pct,
            qini_auc_score=qini_auc,
            uplift_parquet_uri=pq_uri,
            segments=segment_models,
            top_persuadables=customer_items[:15],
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
