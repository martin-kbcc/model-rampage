from __future__ import annotations

import inspect
import io
import time
from typing import Any, Literal

import numpy as np
import pandas as pd
import tabicl
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from rampage_contracts import (
    ArtifactStore,
    BacktestMetrics,
    FeatureDriver,
    HardwareBracket,
    PredictRequest,
    PredictResponse,
    TabularSummary,
    ValidateRequest,
    ValidateResponse,
    ValidationIssue,
)

ProblemType = Literal["binary", "multiclass", "regression"]

BRACKET_MAX_CONTEXT_ROWS: dict[HardwareBracket, int] = {
    "cpu": 2_000,
    "gpu_entry_4gb": 5_000,
    "gpu_mid_12gb": 15_000,
    "gpu_pro_24gb": 30_000,
}

ID_NAME_TOKENS = {"id", "uuid", "guid", "row_id", "index", "email", "phone"}


def _load_dataframe(store: ArtifactStore, input_uri: str) -> pd.DataFrame:
    raw = store.download_bytes(input_uri)
    lower = input_uri.lower()
    if lower.endswith(".parquet"):
        return pd.read_parquet(io.BytesIO(raw))
    if lower.endswith(".csv"):
        df_csv = pd.read_csv(io.BytesIO(raw))
        for col in df_csv.columns:
            s_c = df_csv[col]
            if pd.api.types.is_object_dtype(s_c) or pd.api.types.is_string_dtype(s_c):
                stripped = s_c.astype("string").str.strip()
                cleaned_str = stripped.replace({"": pd.NA, "na": pd.NA, "n/a": pd.NA, "null": pd.NA, "none": pd.NA, "nan": pd.NA, "NA": pd.NA, "N/A": pd.NA, "NULL": pd.NA, "None": pd.NA, "NaN": pd.NA})
                non_blank = cleaned_str.dropna()
                if len(non_blank) > 0:
                    num_try = pd.to_numeric(non_blank.str.replace(",", "", regex=False), errors="coerce")
                    if float(num_try.notna().mean()) >= 0.80:
                        full_num = pd.to_numeric(cleaned_str.str.replace(",", "", regex=False), errors="coerce")
                        df_csv[col] = full_num.astype("float64")
        return df_csv
    raise ValueError(f"Unsupported tabular format for {input_uri}. Expected .csv or .parquet")


def _detect_target_column(df: pd.DataFrame, params: dict[str, Any]) -> str | None:
    explicit = params.get("target_column")
    if explicit and explicit in df.columns:
        return str(explicit)

    cols_lower = {c.lower(): c for c in df.columns}
    for cand in (
        "target",
        "label",
        "churn",
        "y",
        "fraud",
        "default",
        "converted",
        "outcome",
        "class",
        "price",
    ):
        if cand in cols_lower:
            return cols_lower[cand]

    non_id = [c for c in df.columns if c.lower() not in ID_NAME_TOKENS and not c.lower().endswith("_id")]
    return non_id[-1] if non_id else (df.columns[-1] if len(df.columns) > 0 else None)


def _infer_problem_type(y: pd.Series, params: dict[str, Any]) -> ProblemType:
    explicit = params.get("problem_type")
    if explicit in {"binary", "multiclass", "regression"}:
        return explicit

    clean = y.dropna()
    n_unique = int(clean.nunique())
    if n_unique <= 2:
        return "binary"

    if not pd.api.types.is_numeric_dtype(clean) or pd.api.types.is_bool_dtype(clean):
        return "multiclass"

    clean_vals = clean.to_numpy(dtype=np.float64, copy=True)
    is_int_like = bool(np.all(np.isclose(clean_vals % 1.0, 0.0)))
    if is_int_like and n_unique <= min(15, max(3, len(clean) // 25)):
        return "multiclass"
    return "regression"


def _detect_id_and_leakage_columns(
    df_labeled: pd.DataFrame,
    feature_cols: list[str],
    y_encoded: np.ndarray,
) -> tuple[list[str], list[str], list[str]]:
    """Separates high-cardinality IDs and >=0.985 target/missingness leaks from clean features."""
    kept: list[str] = []
    dropped_leaks: list[str] = []
    warnings: list[str] = []
    n_rows = len(df_labeled)
    y_float = np.array(y_encoded, dtype=np.float64, copy=True)
    y_std = float(np.std(y_float))

    for col in feature_cols:
        s = df_labeled[col]
        if int(s.nunique(dropna=False)) <= 1:
            continue

        if y_std > 1e-8:
            null_mask = s.isna().to_numpy(dtype=np.float64, copy=True)
            if 0.0 < float(np.std(null_mask)) and abs(float(np.corrcoef(null_mask, y_float)[0, 1])) >= 0.95:
                dropped_leaks.append(col)
                warnings.append(f"Blocked post-event missingness leak in '{col}'.")
                continue

        n_uniq = int(s.nunique(dropna=True))

        col_low = col.lower()
        is_string_col = pd.api.types.is_string_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype)
        uniq_ratio = n_uniq / max(n_rows, 1)

        if is_string_col and uniq_ratio > 0.92 and n_rows >= 30:
            dropped_leaks.append(col)
            warnings.append(f"Dropped high-cardinality identifier column '{col}' ({uniq_ratio:.0%} unique).")
            continue

        if (col_low in ID_NAME_TOKENS or col_low.endswith(("_id", "_uuid"))) and uniq_ratio > 0.95:
            dropped_leaks.append(col)
            warnings.append(f"Dropped unique ID key '{col}' to prevent row-index memorization.")
            continue

        if y_std > 1e-8:
            null_mask = s.isna().to_numpy(dtype=np.float64, copy=True)
            if 0.0 < float(np.std(null_mask)) and abs(float(np.corrcoef(null_mask, y_float)[0, 1])) >= 0.98:
                dropped_leaks.append(col)
                warnings.append(f"Blocked post-event missingness leak in '{col}'.")
                continue

            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                vals = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64, copy=True)
            else:
                vals = pd.factorize(s, use_na_sentinel=True)[0].astype(np.float64, copy=True)

            valid = np.isfinite(vals)
            if valid.sum() >= 10 and float(np.std(vals[valid])) > 1e-8:
                corr = abs(float(np.corrcoef(vals[valid], y_float[valid])[0, 1]))
                if corr >= 0.985:
                    dropped_leaks.append(col)
                    warnings.append(f"Blocked near-perfect target clone '{col}' (|r|={corr:.3f}).")
                    continue

        kept.append(col)

    return kept, dropped_leaks, warnings


def _encode_features(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Pandas 3.1 Copy-on-Write safe numeric & ordinal encoding."""
    encoded_cols: dict[str, np.ndarray] = {}

    for col in feature_cols:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            # Cast booleans explicitly to float32 (avoids Pandas 3.1 bool-drop issue in TabICL)
            arr = pd.to_numeric(s.astype("float32"), errors="coerce").to_numpy(dtype=np.float32, copy=True)
            encoded_cols[col] = arr
        elif pd.api.types.is_numeric_dtype(s):
            arr = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float32, copy=True)
            arr[~np.isfinite(arr)] = np.nan
            encoded_cols[col] = arr
        elif pd.api.types.is_datetime64_any_dtype(s):
            ts = pd.to_datetime(s, errors="coerce")
            na_mask = ts.isna().to_numpy(dtype=bool, copy=True)
            epoch_days = (ts.astype("int64").to_numpy(copy=True) // 86_400_000_000_000).astype(np.float32)
            epoch_days[na_mask] = np.nan
            encoded_cols[f"{col}_epoch_days"] = epoch_days
            encoded_cols[f"{col}_dayofweek"] = ts.dt.dayofweek.to_numpy(dtype=np.float32, copy=True)
        else:
            codes = pd.Categorical(s).codes.astype(np.float32, copy=True)
            encoded_cols[col] = codes

    return pd.DataFrame(encoded_cols, index=df.index)


def _build_specialist_estimator(
    problem_type: ProblemType,
    device: str,
) -> tuple[Any, str]:
    if problem_type in {"binary", "multiclass"}:
        cls = tabicl.TabICLClassifier
        model_name = "TabICLv2-Classifier"
    else:
        cls = getattr(tabicl, "TabICLRegressor", None)
        if cls is not None:
            model_name = "TabICLv2-Regressor"
        else:
            return HistGradientBoostingRegressor(random_state=42), "HistGBR-Fallback"

    sig = inspect.signature(cls.__init__)
    kwargs: dict[str, Any] = {}
    if "device" in sig.parameters:
        kwargs["device"] = device
    if "n_estimators" in sig.parameters:
        kwargs["n_estimators"] = 8 if device == "cpu" else 16
    if "random_state" in sig.parameters:
        kwargs["random_state"] = 42
    if "verbose" in sig.parameters:
        kwargs["verbose"] = False
    return cls(**kwargs), model_name


def _build_linear_baseline(problem_type: ProblemType) -> Any:
    if problem_type in {"binary", "multiclass"}:
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=500, random_state=42),
        )
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Ridge(alpha=1.0),
    )


def _score_predictions(
    problem_type: ProblemType,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
) -> tuple[str, float]:
    if problem_type == "binary" and y_prob is not None:
        col = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
        return "ROC_AUC", float(roc_auc_score(y_true, col))
    if problem_type == "multiclass":
        return "Macro_F1", float(f1_score(y_true, y_pred, average="macro"))
    return "RMSE", float(root_mean_squared_error(y_true, y_pred))


def _compute_permutation_drivers(
    model: Any,
    X_val: np.ndarray,
    feature_names: list[str],
    y_val: np.ndarray,
    problem_type: ProblemType,
) -> list[FeatureDriver]:
    rng = np.random.default_rng(42)
    sample_n = min(len(X_val), 400)
    idx = rng.choice(len(X_val), size=sample_n, replace=False)
    X_sub = np.array(X_val[idx], dtype=np.float32, copy=True)
    y_sub = np.array(y_val[idx], copy=True)

    base_prob = model.predict_proba(X_sub) if problem_type == "binary" else None
    base_pred = model.predict(X_sub)
    _, base_score = _score_predictions(problem_type, y_sub, base_pred, base_prob)
    higher_is_better = problem_type != "regression"

    raw_drops: dict[str, float] = {}
    for col_idx, col_name in enumerate(feature_names):
        X_perm = X_sub.copy()
        X_perm[:, col_idx] = rng.permutation(X_perm[:, col_idx])
        p_prob = model.predict_proba(X_perm) if problem_type == "binary" else None
        p_pred = model.predict(X_perm)
        _, p_score = _score_predictions(problem_type, y_sub, p_pred, p_prob)
        drop = (base_score - p_score) if higher_is_better else (p_score - base_score)
        raw_drops[col_name] = max(0.0, float(drop))

    total = sum(raw_drops.values())
    ranked = sorted(raw_drops.items(), key=lambda kv: kv[1], reverse=True)[:8]
    return [
        FeatureDriver(
            feature=feat,
            importance=round(val / total, 4) if total > 1e-9 else 0.0,
        )
        for feat, val in ranked
    ]


def validate_tabular(store: ArtifactStore, req: ValidateRequest) -> ValidateResponse:
    issues: list[ValidationIssue] = []
    try:
        df = _load_dataframe(store, req.input_uri)
    except Exception as exc:
        return ValidateResponse(
            valid=False,
            issues=[ValidationIssue(severity="error", code="LOAD_ERROR", message=str(exc))],
        )

    target_col = _detect_target_column(df, req.parameters)
    if not target_col or target_col not in df.columns:
        issues.append(
            ValidationIssue(
                severity="error",
                code="MISSING_TARGET",
                message="Could not determine a target column to predict.",
            )
        )
    else:
        labeled_count = int(df[target_col].notna().sum())
        if labeled_count < 20:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="INSUFFICIENT_LABELS",
                    message=f"Need at least 20 labeled in-context rows (found {labeled_count}).",
                    column=target_col,
                )
            )

    if len(df.columns) < 2:
        issues.append(
            ValidationIssue(
                severity="error",
                code="NO_FEATURES",
                message="Dataset must contain at least 1 feature column plus the target column.",
            )
        )

    has_errors = any(i.severity == "error" for i in issues)
    return ValidateResponse(
        valid=not has_errors,
        inferred_schema={c: str(dt) for c, dt in df.dtypes.items()},
        row_count=len(df),
        issues=issues,
    )


def run_tabular(store: ArtifactStore, req: PredictRequest) -> PredictResponse:
    t0 = time.perf_counter()
    try:
        df = _load_dataframe(store, req.input_uri)
        target_col = _detect_target_column(df, req.parameters)
        if not target_col or target_col not in df.columns:
            raise ValueError("Valid target_column is required.")

        problem_type = _infer_problem_type(df[target_col], req.parameters)
        labeled_mask = df[target_col].notna().to_numpy(dtype=bool, copy=True)
        df_labeled = df.loc[labeled_mask].copy()
        df_unlabeled = df.loc[~labeled_mask].copy()

        if len(df_labeled) < 20:
            raise ValueError(f"Need at least 20 labeled rows for in-context tabular inference (got {len(df_labeled)}).")

        label_enc: LabelEncoder | None = None
        if problem_type in {"binary", "multiclass"}:
            label_enc = LabelEncoder()
            y_all = np.array(
                label_enc.fit_transform(df_labeled[target_col].astype(str)),
                dtype=np.int64,
                copy=True,
            )
        else:
            y_all = pd.to_numeric(df_labeled[target_col], errors="coerce").to_numpy(dtype=np.float64, copy=True)

        raw_features = [c for c in df.columns if c != target_col]
        clean_features, dropped_leaks, warnings = _detect_id_and_leakage_columns(
            df_labeled, raw_features, y_all
        )
        if not clean_features:
            raise ValueError("No valid non-leaky feature columns remained after hygiene audit.")

        X_encoded_df = _encode_features(df, clean_features)
        feature_names = list(X_encoded_df.columns)
        X_full_arr = X_encoded_df.to_numpy(dtype=np.float32, copy=True)
        X_labeled = np.array(X_full_arr[labeled_mask], dtype=np.float32, copy=True)

        max_ctx = BRACKET_MAX_CONTEXT_ROWS.get(req.hardware_bracket, 15_000)
        device = "cpu" if req.hardware_bracket == "cpu" or not torch.cuda.is_available() else "cuda"

        strat = y_all if problem_type in {"binary", "multiclass"} else None
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_labeled, y_all, test_size=0.2, random_state=42, stratify=strat
        )
        X_tr = np.array(X_tr[:max_ctx], dtype=np.float32, copy=True)
        X_val = np.array(X_val, dtype=np.float32, copy=True)
        y_tr = np.array(y_tr[:max_ctx], copy=True)
        y_val = np.array(y_val, copy=True)

        val_model, model_name = _build_specialist_estimator(problem_type, device=device)
        val_model.fit(X_tr, y_tr)
        val_prob = val_model.predict_proba(X_val) if problem_type == "binary" else None
        val_pred = val_model.predict(X_val)
        metric_name, spec_score = _score_predictions(problem_type, y_val, val_pred, val_prob)

        baseline = _build_linear_baseline(problem_type)
        baseline.fit(X_tr, y_tr)
        base_prob = baseline.predict_proba(X_val) if problem_type == "binary" else None
        base_pred = baseline.predict(X_val)
        _, base_score = _score_predictions(problem_type, y_val, base_pred, base_prob)

        higher_is_better = problem_type != "regression"
        if higher_is_better:
            rel_imp = ((spec_score - base_score) / max(abs(base_score), 1e-8)) * 100.0
        else:
            rel_imp = ((base_score - spec_score) / max(abs(base_score), 1e-8)) * 100.0

        backtest = BacktestMetrics(
            metric_name=metric_name,
            specialist_score=round(spec_score, 4),
            baseline_name="LogisticRegression" if higher_is_better else "RidgeRegression",
            baseline_score=round(base_score, 4),
            relative_improvement_pct=round(rel_imp, 2),
        )

        top_drivers = _compute_permutation_drivers(val_model, X_val, feature_names, y_val, problem_type)

        if len(df_unlabeled) > 0:
            X_query = np.array(X_full_arr[~labeled_mask], dtype=np.float32, copy=True)
            scored_df = df_unlabeled.reset_index(drop=True).copy()
            ctx_X = np.array(X_labeled[:max_ctx], dtype=np.float32, copy=True)
            ctx_y = np.array(y_all[:max_ctx], copy=True)
            full_model, _ = _build_specialist_estimator(problem_type, device=device)
            full_model.fit(ctx_X, ctx_y)
            preds_raw = full_model.predict(X_query)
            probs_raw = full_model.predict_proba(X_query) if problem_type in {"binary", "multiclass"} else None
        else:
            scored_df = df_labeled.reset_index(drop=True).copy()
            preds_raw = np.zeros(len(X_labeled), dtype=y_all.dtype)
            n_classes = len(label_enc.classes_) if label_enc is not None else 0
            probs_raw = np.zeros((len(X_labeled), n_classes), dtype=np.float64) if n_classes > 0 else None
            splitter = (
                StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
                if strat is not None
                else KFold(n_splits=3, shuffle=True, random_state=42)
            )
            for tr_idx, te_idx in splitter.split(X_labeled, y_all):
                tr_idx_cap = tr_idx[:max_ctx]
                fold_model, _ = _build_specialist_estimator(problem_type, device=device)
                fold_model.fit(
                    np.array(X_labeled[tr_idx_cap], dtype=np.float32, copy=True),
                    np.array(y_all[tr_idx_cap], copy=True),
                )
                X_te = np.array(X_labeled[te_idx], dtype=np.float32, copy=True)
                preds_raw[te_idx] = fold_model.predict(X_te)
                if probs_raw is not None:
                    probs_raw[te_idx] = fold_model.predict_proba(X_te)

        pred_dist: dict[str, float] = {}
        if label_enc is not None and probs_raw is not None:
            decoded = label_enc.inverse_transform(preds_raw.astype(int))
            scored_df["predicted_label"] = decoded
            if problem_type == "binary":
                scored_df["predicted_probability"] = np.round(probs_raw[:, 1], 4)
                sort_col = "predicted_probability"
            else:
                scored_df["predicted_confidence"] = np.round(probs_raw.max(axis=1), 4)
                sort_col = "predicted_confidence"

            vc = pd.Series(decoded).value_counts(normalize=True)
            pred_dist = {str(k): round(float(v), 4) for k, v in vc.items()}
        else:
            scored_df["predicted_value"] = np.round(np.asarray(preds_raw, dtype=np.float64), 4)
            sort_col = "predicted_value"
            pred_dist = {
                "p10": round(float(np.percentile(preds_raw, 10)), 4),
                "p50": round(float(np.percentile(preds_raw, 50)), 4),
                "p90": round(float(np.percentile(preds_raw, 90)), 4),
                "mean": round(float(np.mean(preds_raw)), 4),
            }

        buf = io.BytesIO()
        scored_df.to_parquet(buf, index=False)
        prefix = req.output_prefix.strip("/")
        parquet_uri = store.upload_bytes(
            buf.getvalue(),
            f"{prefix}/scored_tabular.parquet",
            content_type="application/octet-stream",
        )

        preview_cols = [d.feature for d in top_drivers[:5] if d.feature in scored_df.columns]
        extra_cols = [
            c
            for c in ("predicted_label", "predicted_probability", "predicted_confidence", "predicted_value")
            if c in scored_df.columns
        ]
        top_rows_df = scored_df.sort_values(sort_col, ascending=False).head(50)[preview_cols + extra_cols]
        preview_records = top_rows_df.astype(object).where(top_rows_df.notna(), None).to_dict(orient="records")

        canvas_uri = store.put_json(
            {
                "chart_type": "tabular_insights",
                "model_used": model_name,
                "problem_type": problem_type,
                "target_column": target_col,
                "validation_metric": backtest.model_dump(),
                "leakage_columns_dropped": dropped_leaks,
                "top_drivers": [d.model_dump() for d in top_drivers],
                "prediction_distribution": pred_dist,
                "preview_rows": preview_records,
            },
            f"{prefix}/canvas.json",
        )

        summary = TabularSummary(
            model_used=model_name,
            problem_type=problem_type,
            target_column=target_col,
            rows_scored=len(scored_df),
            leakage_columns_dropped=dropped_leaks,
            validation_metric=backtest,
            top_drivers=top_drivers,
            prediction_distribution=pred_dist,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return PredictResponse(
            request_id=req.request_id,
            status="completed",
            output_artifact_uri=parquet_uri,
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
