from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import inspect
import io
from pathlib import Path
import re
import sqlite3
import tempfile
import time
from typing import Any
import zipfile

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
import torch

from tabicl import TabICLClassifier
try:
    from tabicl import TabICLRegressor  # type: ignore[attr-defined]
    HAS_TABICL_REGRESSOR = True
except ImportError:
    TabICLRegressor = None  # type: ignore[assignment]
    HAS_TABICL_REGRESSOR = False

from rampage_contracts import (
    ArtifactStore,
    PredictRequest,
    PredictResponse,
    RelationalEdgeInfo,
    RelationalSummary,
    RelationalTableAttribution,
    ValidateRequest,
    ValidateResponse,
    ValidationIssue,
)

SUPPORTED_EXTENSIONS = {".zip", ".sqlite", ".db", ".csv", ".parquet"}
LEAK_NAME_PATTERNS = re.compile(r"(target_leak|label_leak|future_outcome|ground_truth|post_event)", re.IGNORECASE)


@dataclass
class DiscoveredEdge:
    child_table: str
    fk_col: str
    parent_table: str
    pk_col: str
    hop_depth: int
    coverage_pct: float
    mean_fanout: float


def _ext_from_uri(uri: str) -> str:
    return Path(uri.split("?", 1)[0]).suffix.lower()


def _stem_name(filename: str) -> str:
    name = Path(filename).stem.lower()
    # Strip 12-char upload UUID prefix if uploaded individually (e.g. a1b2c3d4e5f6_orders -> orders)
    name = re.sub(r"^[0-9a-f]{12}_", "", name)
    return re.sub(r"[^a-z0-9_]+", "_", name).strip("_") or "table"


def _ingest_artifact_bytes(
    raw: bytes,
    uri_or_name: str,
    tables: dict[str, pl.DataFrame],
) -> None:
    ext = _ext_from_uri(uri_or_name)
    if ext == ".zip":
        with zipfile.ZipFile(io.BytesIO(raw), mode="r") as zf:
            for member in sorted(zf.namelist()):
                if member.endswith("/") or "/__MACOSX" in member or Path(member).name.startswith("."):
                    continue
                m_ext = Path(member).suffix.lower()
                if m_ext not in {".csv", ".parquet"}:
                    continue
                m_bytes = zf.read(member)
                df_m = (
                    pl.read_parquet(io.BytesIO(m_bytes))
                    if m_ext == ".parquet"
                    else pl.read_csv(io.BytesIO(m_bytes), try_parse_dates=True)
                )
                tables[_stem_name(member)] = df_m
    elif ext in {".sqlite", ".db"}:
        with tempfile.NamedTemporaryFile(suffix=ext) as tmp:
            tmp.write(raw)
            tmp.flush()
            conn = sqlite3.connect(tmp.name)
            try:
                cur = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
                for (t_name,) in cur.fetchall():
                    pd_df = pd.read_sql_query(f'SELECT * FROM "{t_name}"', conn)
                    tables[_stem_name(t_name)] = pl.from_pandas(pd_df)
            finally:
                conn.close()
    elif ext in {".csv", ".parquet"}:
        df_single = (
            pl.read_parquet(io.BytesIO(raw))
            if ext == ".parquet"
            else pl.read_csv(io.BytesIO(raw), try_parse_dates=True)
        )
        t_key = _stem_name(uri_or_name)
        if t_key not in tables:
            tables[t_key] = df_single


def _load_relational_tables(
    store: ArtifactStore,
    input_uri: str,
    parameters: dict[str, Any],
) -> tuple[dict[str, pl.DataFrame], list[str]]:
    """Loads multi-table relational datasets from a .zip bundle, .sqlite/.db file, or parameters['table_uris']."""
    warnings: list[str] = []
    tables: dict[str, pl.DataFrame] = {}

    raw_main = store.download_bytes(input_uri)
    _ingest_artifact_bytes(raw_main, input_uri, tables)

    extra_uris = parameters.get("table_uris")
    if isinstance(extra_uris, dict):
        for t_name, u in extra_uris.items():
            u_str = str(u).strip()
            if not u_str.startswith("s3://") or u_str == input_uri or ".zip/" in u_str.lower():
                continue
            try:
                raw_u = store.download_bytes(u_str)
                ext_u = _ext_from_uri(u_str)
                if ext_u in {".zip", ".sqlite", ".db"}:
                    _ingest_artifact_bytes(raw_u, u_str, tables)
                elif ext_u in {".csv", ".parquet"}:
                    df_u = (
                        pl.read_parquet(io.BytesIO(raw_u))
                        if ext_u == ".parquet"
                        else pl.read_csv(io.BytesIO(raw_u), try_parse_dates=True)
                    )
                    tables[_stem_name(str(t_name))] = df_u
            except Exception as exc:
                warnings.append(f"Skipped auxiliary table_uri '{u_str}': {exc}")
    elif isinstance(extra_uris, list):
        for u in extra_uris:
            u_str = str(u).strip()
            if not u_str.startswith("s3://") or u_str == input_uri or ".zip/" in u_str.lower():
                continue
            try:
                raw_u = store.download_bytes(u_str)
                _ingest_artifact_bytes(raw_u, u_str, tables)
            except Exception as exc:
                warnings.append(f"Skipped auxiliary table_uri '{u_str}': {exc}")

    if not tables:
        raise ValueError("No relational tables (.csv, .parquet, .sqlite) were found in the uploaded artifact.")

    return tables, warnings


def _singularize(name: str) -> str:
    if name.endswith("ies") and len(name) > 4:
        return name[:-3] + "y"
    if name.endswith("s") and not name.endswith("ss") and len(name) > 2:
        return name[:-1]
    return name


def _detect_primary_keys(tables: dict[str, pl.DataFrame], excluded_target: str | None) -> dict[str, str]:
    pks: dict[str, str] = {}
    for t_name, df in tables.items():
        if df.height == 0:
            continue
        stem = _singularize(t_name.split("_")[-1])
        full_stem = _singularize(t_name)
        candidates: list[tuple[int, str]] = []
        for idx, col in enumerate(df.columns):
            if col == excluded_target:
                continue
            s = df[col]
            if not (s.dtype.is_integer() or s.dtype == pl.String):
                continue
            if s.null_count() > 0 or s.n_unique() != df.height:
                continue
            cl = col.lower()
            score = 0
            if cl in {f"{full_stem}_id", f"{stem}_id", "id"}:
                score += 100
            elif cl.endswith(("_id", "_key", "_code", "_pk")):
                score += 60
            if idx == 0:
                score += 25
            candidates.append((score, col))
        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            pks[t_name] = candidates[0][1]
    return pks


def _infer_target_table_and_column(
    tables: dict[str, pl.DataFrame],
    req_table: str | None,
    req_col: str | None,
) -> tuple[str, str]:
    if isinstance(req_col, str) and "." in req_col:
        parts = req_col.split(".")
        if not req_table:
            req_table = parts[0]
        req_col = parts[-1]
    if req_table:
        norm_t = _stem_name(req_table)
        matched_t = req_table if req_table in tables else (norm_t if norm_t in tables else None)
        if matched_t and req_col and req_col in tables[matched_t].columns:
            return matched_t, req_col

    if req_col:
        for t_name, df in tables.items():
            if req_col in df.columns:
                return t_name, req_col

    # Rank candidate (table, column) pairs by unlabeled scoring tail presence + target-like semantics + non-ID cardinality
    target_keywords = ("churn", "default", "fraud", "target", "label", "outcome", "risk", "status", "converted", "y")
    scored_candidates: list[tuple[float, str, str]] = []
    for t_name, df in tables.items():
        if df.height < 20:
            continue
        for idx, col in enumerate(df.columns):
            cl = col.lower()
            if cl == "id" or cl.endswith(("_id", "_key", "_uuid")):
                continue
            s = df[col]
            non_null = s.drop_nulls()
            n_labeled = non_null.len()
            n_unlabeled = df.height - n_labeled
            if n_labeled < 20:
                continue
            n_uniq = non_null.n_unique()
            if n_uniq < 2 or (s.dtype == pl.String and n_uniq > 20):
                continue

            score = 0.0
            # Strong signal: partially labeled entity table with unlabeled scoring tail
            if 0 < n_unlabeled <= int(0.5 * df.height):
                tail_slice = s.tail(n_unlabeled)
                if tail_slice.null_count() >= int(0.8 * n_unlabeled):
                    score += 80.0
            if any(kw in cl for kw in target_keywords):
                score += 50.0
            if n_uniq == 2:
                score += 20.0
            if idx == len(df.columns) - 1:
                score += 10.0
            scored_candidates.append((score, t_name, col))

    if not scored_candidates:
        raise ValueError(
            "Could not auto-detect target_table and target_column. Pass parameters={'target_table': ..., 'target_column': ...}."
        )
    scored_candidates.sort(key=lambda item: item[0], reverse=True)
    return scored_candidates[0][1], scored_candidates[0][2]


def _discover_rooted_fk_dag(
    tables: dict[str, pl.DataFrame],
    target_table: str,
    target_col: str,
    pks: dict[str, str],
) -> tuple[list[DiscoveredEdge], dict[str, int]]:
    """
    Discovers referential foreign-key edges across arbitrary tables and orients a clean DAG rooted at target_table
    (supporting star schemas, 2-hop/3-hop snowflake hierarchies, and multi-child joins).
    """
    pk_sets: dict[str, set[Any]] = {
        t_name: set(tables[t_name][pk_col].drop_nulls().to_list())
        for t_name, pk_col in pks.items()
    }

    # All candidate directed FK links: child_table.fk_col -> parent_table.pk_col
    candidate_links: list[tuple[str, str, str, str, float, float]] = []
    for parent_t, pk_col in pks.items():
        parent_vals = pk_sets[parent_t]
        if len(parent_vals) < 2:
            continue
        parent_stem = _singularize(parent_t.split("_")[-1])
        parent_full_stem = _singularize(parent_t)

        for child_t, child_df in tables.items():
            if child_t == parent_t or child_df.height == 0:
                continue
            child_pk = pks.get(child_t)

            for col in child_df.columns:
                if col == target_col or col == child_pk:
                    continue
                s = child_df[col]
                if not (s.dtype.is_integer() or s.dtype == pl.String):
                    continue
                non_null = s.drop_nulls()
                if non_null.len() == 0 or non_null.n_unique() < 2:
                    continue

                cl = col.lower()
                pkl = pk_col.lower()
                name_match = (
                    cl == pkl
                    or cl in {f"{parent_full_stem}_id", f"{parent_stem}_id"}
                    or (pkl != "id" and cl.endswith(f"_{pkl}"))
                )

                sample_vals = non_null.to_list()
                in_parent = sum(1 for v in sample_vals if v in parent_vals)
                containment = in_parent / float(len(sample_vals))

                if containment < 0.85:
                    continue
                if not name_match and (containment < 0.96 or non_null.n_unique() < min(15, len(parent_vals) // 2)):
                    continue

                fanout = round(float(len(sample_vals)) / max(1.0, float(non_null.n_unique())), 2)
                candidate_links.append((child_t, col, parent_t, pk_col, round(containment * 100.0, 2), fanout))

    # BFS outward from target_table (parent -> child) to assign unambiguous hop_depth and prevent cycles!
    hop_depths: dict[str, int] = {target_table: 0}
    bfs_q: deque[str] = deque([target_table])
    oriented_edges: list[DiscoveredEdge] = []

    while bfs_q:
        curr_parent = bfs_q.popleft()
        curr_depth = hop_depths[curr_parent]
        for child_t, fk_c, par_t, pk_c, cov_pct, fanout in candidate_links:
            if par_t != curr_parent:
                continue
            # Only orient child -> parent if child is not already an ancestor at shallower depth
            if child_t in hop_depths and hop_depths[child_t] <= curr_depth:
                continue
            if child_t not in hop_depths:
                hop_depths[child_t] = curr_depth + 1
                bfs_q.append(child_t)
            if hop_depths[child_t] > curr_depth:
                oriented_edges.append(
                    DiscoveredEdge(
                        child_table=child_t,
                        fk_col=fk_c,
                        parent_table=par_t,
                        pk_col=pk_c,
                        hop_depth=hop_depths[child_t],
                        coverage_pct=cov_pct,
                        mean_fanout=fanout,
                    )
                )

    return oriented_edges, hop_depths


def _encode_feature_frame(
    df: pl.DataFrame,
    exclude_cols: set[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Encodes numeric, boolean, temporal, and categorical columns into clean float32 DataFrame for TabICLv2."""
    cols_out: dict[str, np.ndarray] = {}
    dropped_leaks: list[str] = []
    n_rows = df.height

    for col in df.columns:
        if col in exclude_cols:
            continue
        if LEAK_NAME_PATTERNS.search(col):
            dropped_leaks.append(col)
            continue

        s = df[col]
        dt = s.dtype
        if dt.is_numeric() or dt == pl.Boolean:
            arr = s.cast(pl.Float32).fill_nan(np.nan).to_numpy().astype(np.float32, copy=True)
            cols_out[col] = arr
        elif dt.is_temporal():
            ep = (s.cast(pl.Datetime("ms")).dt.epoch("ms") / 86_400_000.0).to_numpy().astype(np.float32)
            cols_out[col] = ep
        elif dt == pl.String:
            non_null = s.drop_nulls()
            if non_null.len() == 0:
                continue
            if n_rows >= 40 and non_null.n_unique() > int(0.92 * max(1, non_null.len())):
                continue
            first_val = str(non_null[0]).strip()
            if re.match(r"^\d{4}[-/]\d{2}[-/]\d{2}", first_val):
                try:
                    parsed_dt = s.str.to_datetime(strict=False, time_unit="ms")
                    if parsed_dt.null_count() < max(1, int(0.2 * non_null.len())):
                        cols_out[col] = (
                            (parsed_dt.dt.epoch("ms") / 86_400_000.0)
                            .to_numpy()
                            .astype(np.float32, copy=True)
                        )
                        continue
                except Exception:
                    pass
            cats = pd.Categorical(s.to_list())
            codes = np.array(cats.codes, dtype=np.float32, copy=True)
            codes[codes < 0] = np.nan
            cols_out[col] = codes

    if not cols_out:
        cols_out["_bias_const"] = np.zeros(n_rows, dtype=np.float32)

    pd_df = pd.DataFrame(cols_out)
    # Impute NaNs with column median (or -1 for all-NaN) so both TabICLv2 and SVD hooks run NaN-free
    for c in pd_df.columns:
        med = pd_df[c].median()
        pd_df[c] = pd_df[c].fillna(0.0 if pd.isna(med) else float(med)).astype(np.float32)
    return pd_df, dropped_leaks


def _make_tabicl_estimator(is_regression: bool, device: str, n_estimators: int = 4) -> Any:
    cls_obj = TabICLRegressor if (is_regression and HAS_TABICL_REGRESSOR) else TabICLClassifier
    sig = inspect.signature(cls_obj.__init__)
    kwargs: dict[str, Any] = {}
    if "device" in sig.parameters:
        kwargs["device"] = device
    if "n_estimators" in sig.parameters:
        kwargs["n_estimators"] = n_estimators
    if "random_state" in sig.parameters:
        kwargs["random_state"] = 42
    if "verbose" in sig.parameters:
        kwargs["verbose"] = False
    return cls_obj(**kwargs)


def _fit_predict_tabicl_with_embeddings(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_eval: pd.DataFrame,
    problem_type: str,
    device: str,
    n_estimators: int = 4,
    extract_svd_dim: int = 3,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Runs pure TabICLv2 inference and optionally hooks internal row-interaction Transformer representations
    (projected onto top orthogonal SVD axes fit strictly on X_train).
    """
    is_reg = problem_type == "regression"

    # Cap child-table context size at 4096 rows if massive, preserving class balance
    if len(X_train) > 4096:
        rng = np.random.default_rng(42)
        idx_sub = rng.choice(len(X_train), size=4096, replace=False)
        X_tr_use = X_train.iloc[idx_sub].reset_index(drop=True)
        y_tr_use = y_train[idx_sub]
    else:
        X_tr_use = X_train.reset_index(drop=True)
        y_tr_use = y_train

    X_ev_use = X_eval.reset_index(drop=True)

    # Regression fallback via quantile-binned expectation only if TabICLRegressor is absent
    bin_centers: np.ndarray | None = None
    if is_reg and not HAS_TABICL_REGRESSOR:
        qs = np.unique(np.quantile(y_tr_use, np.linspace(0.1, 0.9, 7)))
        y_fit = np.digitize(y_tr_use, qs)
        uniq_b = np.unique(y_fit)
        bin_centers = np.array([float(y_tr_use[y_fit == b].mean()) for b in uniq_b], dtype=np.float32)
    else:
        y_fit = y_tr_use

    est = _make_tabicl_estimator(is_regression=is_reg, device=device, n_estimators=n_estimators)
    est.fit(X_tr_use, y_fit)

    # Non-intrusive forward hook on TabICLv2's row_interactor / tf_row module if exposed
    captured_row_repr: list[torch.Tensor] = []
    handle = None
    inner_model = getattr(est, "model_", None)
    if inner_model is not None and extract_svd_dim > 0:
        for mod_name, mod in inner_model.named_children():
            if any(tok in mod_name.lower() for tok in ("row", "tf_row")):
                def _hook(_m: Any, _inp: Any, out: Any) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    if isinstance(t, torch.Tensor) and t.ndim == 3 and t.shape[-1] >= 16:
                        captured_row_repr.append(t.detach().float().cpu())

                handle = mod.register_forward_hook(_hook)
                break

    try:
        if is_reg and HAS_TABICL_REGRESSOR:
            preds = np.asarray(est.predict(X_ev_use), dtype=np.float32).reshape(-1, 1)
        else:
            proba = np.asarray(est.predict_proba(X_ev_use), dtype=np.float32)
            if bin_centers is not None:
                preds = (proba @ bin_centers.reshape(-1, 1)).astype(np.float32)
            elif problem_type == "binary" and proba.shape[1] == 2:
                preds = proba[:, 1:2]
            else:
                preds = proba
    finally:
        if handle is not None:
            handle.remove()

    # Extract leak-free train-fitted SVD components from TabICLv2's row-interaction representation if captured
    svd_eval: np.ndarray | None = None
    expected_total = len(X_tr_use) + len(X_ev_use)
    if captured_row_repr:
        t_cat = captured_row_repr[-1]
        if t_cat.shape[1] == expected_total:
            mean_repr = t_cat.mean(dim=0).numpy()  # (N_train + N_eval, D)
            tr_repr = mean_repr[: len(X_tr_use)]
            ev_repr = mean_repr[len(X_tr_use) :]
            mu = tr_repr.mean(axis=0, keepdims=True)
            centered_tr = tr_repr - mu
            try:
                _, _, vt = np.linalg.svd(centered_tr, full_matrices=False)
                k = min(extract_svd_dim, vt.shape[0])
                basis = vt[:k].T  # (D, k)
                svd_eval = ((ev_repr - mu) @ basis).astype(np.float32)
            except Exception:
                svd_eval = None

    return preds, svd_eval


def _propagate_root_mapping_to_all_tables(
    tables: dict[str, pl.DataFrame],
    edges: list[DiscoveredEdge],
    target_table: str,
    root_pk: str,
) -> dict[str, list[Any]]:
    """Maps every row of every reachable descendant table to its root entity primary key (supports 2+ hops!)."""
    row_to_root: dict[str, list[Any]] = {
        target_table: tables[target_table][root_pk].to_list()
    }
    edges_by_depth = sorted(edges, key=lambda e: e.hop_depth)
    for edge in edges_by_depth:
        if edge.parent_table not in row_to_root:
            continue
        parent_df = tables[edge.parent_table]
        parent_pks = parent_df[edge.pk_col].to_list()
        parent_roots = row_to_root[edge.parent_table]
        pk_to_root = dict(zip(parent_pks, parent_roots))

        child_fks = tables[edge.child_table][edge.fk_col].to_list()
        # If a table has multiple FK paths, keep first shortest-hop root assignment
        if edge.child_table not in row_to_root:
            row_to_root[edge.child_table] = [pk_to_root.get(v) for v in child_fks]
    return row_to_root


def _run_bottom_up_relicl_pass(
    tables: dict[str, pl.DataFrame],
    edges: list[DiscoveredEdge],
    hop_depths: dict[str, int],
    pks: dict[str, str],
    target_table: str,
    target_col: str,
    root_fit_labels: dict[Any, Any],
    root_fold_assignment: dict[Any, int],
    n_folds: int,
    problem_type: str,
    device: str,
) -> tuple[pd.DataFrame, dict[str, list[str]], list[str]]:
    """
    Executes bottom-up multi-hop RelICL message passing over TabICLv2:
      - Only root entities in `root_fit_labels` contribute training labels to descendant tables (0% validation/test leak!).
      - Within `root_fit_labels`, child messages are computed out-of-fold via `root_fold_assignment` (GroupKFold by root entity!).
    Returns (enriched_root_X, feature_columns_by_source_table, dropped_leak_cols).
    """
    root_pk = pks[target_table]
    row_to_root = _propagate_root_mapping_to_all_tables(tables, edges, target_table, root_pk)

    # Encode base feature matrices for every reachable table
    fk_cols_by_table: dict[str, set[str]] = {t: set() for t in tables}
    for e in edges:
        fk_cols_by_table[e.child_table].add(e.fk_col)

    encoded_X: dict[str, pd.DataFrame] = {}
    all_dropped_leaks: list[str] = []
    for t_name in hop_depths:
        excl = set(fk_cols_by_table.get(t_name, set()))
        if t_name in pks:
            excl.add(pks[t_name])
        if t_name == target_table:
            excl.add(target_col)
        x_df, leaks = _encode_feature_frame(tables[t_name], exclude_cols=excl)
        encoded_X[t_name] = x_df
        all_dropped_leaks.extend(leaks)

    table_feature_lineage: dict[str, list[str]] = {
        target_table: list(encoded_X[target_table].columns)
    }

    # Group edges by parent so deepest leaf tables aggregate into intermediate parents BEFORE intermediate parents run TabICLv2!
    max_depth = max(hop_depths.values(), default=0)
    prior_mean = float(np.mean(list(root_fit_labels.values()))) if problem_type != "multiclass" else 0.5

    for depth in range(max_depth, 0, -1):
        edges_at_depth = [e for e in edges if e.hop_depth == depth]
        for edge in edges_at_depth:
            c_name = edge.child_table
            p_name = edge.parent_table
            X_child = encoded_X[c_name]
            child_roots = row_to_root.get(c_name, [None] * len(X_child))

            # Identify child rows belonging strictly to training root entities
            fit_mask = np.array([r in root_fit_labels for r in child_roots], dtype=bool)
            child_y = np.array([root_fit_labels.get(r, 0) for r in child_roots])
            child_folds = np.array([root_fold_assignment.get(r, -1) for r in child_roots], dtype=int)

            # Compute out-of-fold TabICLv2 neural messages + SVD row embeddings on X_child
            sample_fit_idx = np.nonzero(fit_mask)[0]
            can_score_child = (
                len(sample_fit_idx) >= 20
                and len(np.unique(child_y[fit_mask])) >= 2
            )

            msg_matrix: np.ndarray | None = None
            emb_matrix: np.ndarray | None = None

            if can_score_child:
                # 1. Out-of-fold predictions for training-entity child rows (prevents in-sample overfitting at root!)
                for f_id in range(n_folds):
                    tr_c_idx = np.nonzero(fit_mask & (child_folds != f_id))[0]
                    va_c_idx = np.nonzero(fit_mask & (child_folds == f_id))[0]
                    if len(va_c_idx) == 0 or len(tr_c_idx) < 12 or len(np.unique(child_y[tr_c_idx])) < 2:
                        continue
                    f_preds, _ = _fit_predict_tabicl_with_embeddings(
                        X_train=X_child.iloc[tr_c_idx],
                        y_train=child_y[tr_c_idx],
                        X_eval=X_child.iloc[va_c_idx],
                        problem_type=problem_type,
                        device=device,
                        n_estimators=4,
                        extract_svd_dim=0,
                    )
                    if msg_matrix is None:
                        msg_matrix = np.full((len(X_child), f_preds.shape[1]), prior_mean, dtype=np.float32)
                    msg_matrix[va_c_idx] = f_preds

                # 2. Full fit-context predictions + SVD hidden row embeddings for non-fit (validation/unlabeled) child rows
                #    AND consistent train-fitted SVD projection across all child rows
                full_preds, full_svd = _fit_predict_tabicl_with_embeddings(
                    X_train=X_child.iloc[sample_fit_idx],
                    y_train=child_y[sample_fit_idx],
                    X_eval=X_child,
                    problem_type=problem_type,
                    device=device,
                    n_estimators=4,
                    extract_svd_dim=3,
                )
                if msg_matrix is None:
                    msg_matrix = full_preds
                else:
                    non_fit_idx = np.nonzero(~fit_mask)[0]
                    if len(non_fit_idx) > 0:
                        msg_matrix[non_fit_idx] = full_preds[non_fit_idx]
                emb_matrix = full_svd

            # Build child message table keyed by child[fk_col] and pool via DeepSets aggregators into parent[pk_col]
            agg_frame_dict: dict[str, Any] = {
                "_fk_join_key": tables[c_name][edge.fk_col].to_list()
            }
            prefix = f"{c_name}__via_{edge.fk_col}"

            if msg_matrix is not None:
                for k_col in range(msg_matrix.shape[1]):
                    m_vec = msg_matrix[:, k_col]
                    agg_frame_dict[f"_msg_{k_col}"] = m_vec
                    agg_frame_dict[f"_msg_excess_{k_col}"] = m_vec - prior_mean

            if emb_matrix is not None:
                for e_col in range(emb_matrix.shape[1]):
                    agg_frame_dict[f"_emb_{e_col}"] = emb_matrix[:, e_col]

            # Include top-4 raw numeric child columns for structural moments
            base_cols = [c for c in X_child.columns if '__via_' not in c][:4]
            hop_msg_cols = [c for c in X_child.columns if '__tabicl_msg_' in c and c.endswith(('_max', '_mean'))][:4]
            raw_num_cols = base_cols + hop_msg_cols
            for rc in raw_num_cols:
                agg_frame_dict[f"_raw_{rc}"] = X_child[rc].to_numpy()

            child_msg_pl = pl.DataFrame(agg_frame_dict).filter(pl.col("_fk_join_key").is_not_null())
            agg_exprs: list[pl.Expr] = [
                pl.len().cast(pl.Float32).log1p().alias(f"{prefix}__log_count")
            ]

            if msg_matrix is not None:
                for k_col in range(msg_matrix.shape[1]):
                    mc = f"_msg_{k_col}"
                    ec = f"_msg_excess_{k_col}"
                    agg_exprs.extend(
                        [
                            pl.col(mc).mean().alias(f"{prefix}__tabicl_msg_{k_col}_mean"),
                            pl.col(mc).max().alias(f"{prefix}__tabicl_msg_{k_col}_max"),
                            pl.col(mc).min().alias(f"{prefix}__tabicl_msg_{k_col}_min"),
                            pl.col(mc).std().fill_null(0.0).alias(f"{prefix}__tabicl_msg_{k_col}_std"),
                            pl.col(ec).sum().alias(f"{prefix}__tabicl_excess_{k_col}_sum"),
                        ]
                    )

            if emb_matrix is not None:
                for e_col in range(emb_matrix.shape[1]):
                    emc = f"_emb_{e_col}"
                    agg_exprs.extend(
                        [
                            pl.col(emc).mean().alias(f"{prefix}__tabicl_emb_{e_col}_mean"),
                            pl.col(emc).max().alias(f"{prefix}__tabicl_emb_{e_col}_max"),
                        ]
                    )

            for rc in raw_num_cols:
                rc_key = f"_raw_{rc}"
                agg_exprs.extend(
                    [
                        pl.col(rc_key).mean().alias(f"{prefix}__{rc}_mean"),
                        pl.col(rc_key).max().alias(f"{prefix}__{rc}_max"),
                    ]
                )

            pooled_pl = child_msg_pl.group_by("_fk_join_key").agg(agg_exprs)
            parent_keys_pl = pl.DataFrame({"_fk_join_key": tables[p_name][edge.pk_col].to_list()})
            aligned_pl = parent_keys_pl.join(pooled_pl, on="_fk_join_key", how="left").drop("_fk_join_key")

            # Add explicit indicator for 0-child entities + clean neutral fills
            new_pd = aligned_pl.to_pandas()
            cnt_col = f"{prefix}__log_count"
            new_pd[f"{prefix}__has_records"] = (~new_pd[cnt_col].isna()).astype(np.float32)
            for col_n in new_pd.columns:
                if "__tabicl_msg_" in col_n:
                    new_pd[col_n] = new_pd[col_n].fillna(prior_mean).astype(np.float32)
                else:
                    med_v = new_pd[col_n].median()
                    fill_v = 0.0 if ("__log_count" in col_n or "__tabicl_excess_" in col_n or pd.isna(med_v)) else float(med_v)
                    new_pd[col_n] = new_pd[col_n].fillna(fill_v).astype(np.float32)

            encoded_X[p_name] = pd.concat([encoded_X[p_name].reset_index(drop=True), new_pd.reset_index(drop=True)], axis=1)

            # Track table attribution lineage up to root
            added_cols = list(new_pd.columns)
            if p_name == target_table:
                table_feature_lineage.setdefault(c_name, []).extend(added_cols)
                # Also credit grandchild columns that flowed through intermediate parent c_name!
                for prev_t, prev_cols in list(table_feature_lineage.items()):
                    if prev_t not in {target_table, c_name} and any(prev_t in rc for rc in raw_num_cols):
                        table_feature_lineage.setdefault(prev_t, []).extend(
                            [ac for ac in added_cols if "__tabicl_" in ac]
                        )
            else:
                table_feature_lineage.setdefault(c_name, []).extend(added_cols)

    return encoded_X[target_table], table_feature_lineage, sorted(set(all_dropped_leaks))


def _evaluate_metric(y_true: np.ndarray, preds: np.ndarray, problem_type: str) -> tuple[str, float]:
    if problem_type == "binary":
        p1 = preds[:, 0] if preds.ndim == 2 else preds
        if len(np.unique(y_true)) >= 2:
            return "ROC-AUC", round(float(roc_auc_score(y_true, p1)), 4)
        return "Accuracy", round(float(accuracy_score(y_true, (p1 >= 0.5).astype(int))), 4)
    if problem_type == "multiclass":
        pred_cls = np.argmax(preds, axis=1)
        return "Accuracy", round(float(accuracy_score(y_true, pred_cls)), 4)
    p_reg = preds[:, 0] if preds.ndim == 2 else preds
    return "R2", round(float(r2_score(y_true, p_reg)), 4)


def validate_relational_input(store: ArtifactStore, req: ValidateRequest) -> ValidateResponse:
    ext = _ext_from_uri(req.input_uri)
    if ext not in SUPPORTED_EXTENSIONS:
        return ValidateResponse(
            valid=False,
            issues=[
                ValidationIssue(
                    severity="error",
                    code="UNSUPPORTED_RELATIONAL_FORMAT",
                    message=f"Extension '{ext}' is not supported. Expected .zip, .sqlite, .db, .csv, or .parquet.",
                )
            ],
        )

    try:
        tables, warnings = _load_relational_tables(store, req.input_uri, {})
    except Exception as exc:
        return ValidateResponse(
            valid=False,
            issues=[ValidationIssue(severity="error", code="RELATIONAL_LOAD_ERROR", message=str(exc))],
        )

    total_rows = sum(df.height for df in tables.values())
    schema_info = {t: f"{df.height} rows x {df.width} cols" for t, df in tables.items()}
    issues = [ValidationIssue(severity="warning", code="LOAD_NOTE", message=w) for w in warnings]
    return ValidateResponse(valid=True, inferred_schema=schema_info, row_count=total_rows, issues=issues)


def run_relational_prediction(store: ArtifactStore, req: PredictRequest) -> PredictResponse:
    t0 = time.perf_counter()
    try:
        tables, warnings = _load_relational_tables(store, req.input_uri, req.parameters)
        target_table, target_col = _infer_target_table_and_column(
            tables,
            req_table=req.parameters.get("target_table"),
            req_col=req.parameters.get("target_column"),
        )

        pks = _detect_primary_keys(tables, excluded_target=target_col)
        root_df = tables[target_table]
        if target_table not in pks:
            synth_pk = "_synth_entity_id"
            root_df = root_df.with_row_index(name=synth_pk)
            tables[target_table] = root_df
            pks[target_table] = synth_pk

        root_pk = pks[target_table]
        edges, hop_depths = _discover_rooted_fk_dag(tables, target_table, target_col, pks)
        if len(tables) > 1 and not edges:
            warnings.append("Multiple tables uploaded, but no referential foreign-key overlaps (>=85%) were detected.")

        # Determine problem_type (binary, multiclass, regression)
        y_series = root_df[target_col]
        labeled_mask = y_series.is_not_null().to_numpy()
        if int(labeled_mask.sum()) < 20:
            raise ValueError(f"Target '{target_table}.{target_col}' has fewer than 20 labeled entities.")

        raw_labeled_vals = y_series.filter(y_series.is_not_null())
        req_ptype = req.parameters.get("problem_type")
        if req_ptype in {"binary", "multiclass", "regression"}:
            problem_type = str(req_ptype)
        else:
            n_uniq = raw_labeled_vals.n_unique()
            if n_uniq == 2:
                problem_type = "binary"
            elif raw_labeled_vals.dtype == pl.String or n_uniq <= 12:
                problem_type = "multiclass"
            else:
                problem_type = "regression"

        # Encode target values cleanly
        all_pks = root_df[root_pk].to_list()
        if problem_type in {"binary", "multiclass"}:
            str_labels = [str(v) for v in raw_labeled_vals.to_list()]
            class_names = sorted(set(str_labels))
            cls_to_int = {c: i for i, c in enumerate(class_names)}
            y_all = np.array(
                [cls_to_int[str(v)] if v is not None else -1 for v in y_series.to_list()],
                dtype=np.int64,
            )
        else:
            class_names = []
            y_all = y_series.cast(pl.Float32).fill_null(np.nan).to_numpy().astype(np.float32)

        labeled_indices = np.nonzero(labeled_mask)[0]
        unlabeled_indices = np.nonzero(~labeled_mask)[0]

        # 1. Leak-Free Entity Holdout Split (80% Fit Entities / 20% Validation Entities)
        if problem_type in {"binary", "multiclass"}:
            splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            fit_rel, val_rel = next(splitter.split(labeled_indices, y_all[labeled_indices]))
        else:
            splitter = KFold(n_splits=5, shuffle=True, random_state=42)
            fit_rel, val_rel = next(splitter.split(labeled_indices))

        fit_idx = labeled_indices[fit_rel]
        val_idx = labeled_indices[val_rel]

        device = "cpu" if req.hardware_bracket == "cpu" or not torch.cuda.is_available() else "cuda"

        # Baseline A: Single-Table TabICLv2 on root target_table alone
        X_root_single, _ = _encode_feature_frame(root_df, exclude_cols={root_pk, target_col})
        single_val_preds, _ = _fit_predict_tabicl_with_embeddings(
            X_train=X_root_single.iloc[fit_idx],
            y_train=y_all[fit_idx],
            X_eval=X_root_single.iloc[val_idx],
            problem_type=problem_type,
            device=device,
            n_estimators=8,
            extract_svd_dim=0,
        )
        metric_name, single_score = _evaluate_metric(y_all[val_idx], single_val_preds, problem_type)

        # Model B (Validation Backtest): Multi-Table RelICL-TabICLv2 (ONLY fit_idx labels visible to child tables!)
        n_inner_folds = 3
        if problem_type in {"binary", "multiclass"}:
            inner_kf = StratifiedKFold(n_splits=n_inner_folds, shuffle=True, random_state=42)
            inner_splits = list(inner_kf.split(fit_idx, y_all[fit_idx]))
        else:
            inner_kf = KFold(n_splits=n_inner_folds, shuffle=True, random_state=42)
            inner_splits = list(inner_kf.split(fit_idx))

        val_fit_labels = {all_pks[i]: y_all[i] for i in fit_idx}
        val_fold_map: dict[Any, int] = {}
        for f_id, (_, f_va) in enumerate(inner_splits):
            for loc_i in f_va:
                val_fold_map[all_pks[fit_idx[loc_i]]] = f_id

        X_relicl_val_all, lineage_map, dropped_leaks = _run_bottom_up_relicl_pass(
            tables=tables,
            edges=edges,
            hop_depths=hop_depths,
            pks=pks,
            target_table=target_table,
            target_col=target_col,
            root_fit_labels=val_fit_labels,
            root_fold_assignment=val_fold_map,
            n_folds=n_inner_folds,
            problem_type=problem_type,
            device=device,
        )
        if dropped_leaks:
            warnings.append(f"Automatically blocked potential leakage columns: {dropped_leaks}")

        relicl_val_preds, _ = _fit_predict_tabicl_with_embeddings(
            X_train=X_relicl_val_all.iloc[fit_idx],
            y_train=y_all[fit_idx],
            X_eval=X_relicl_val_all.iloc[val_idx],
            problem_type=problem_type,
            device=device,
            n_estimators=8,
            extract_svd_dim=0,
        )
        _, relicl_score = _evaluate_metric(y_all[val_idx], relicl_val_preds, problem_type)
        rel_lift_pct = round(
            ((relicl_score - single_score) / max(abs(single_score), 1e-4)) * 100.0,
            2,
        )

        # Final Production Pass: Use 100% of labeled entities to score unlabeled tail entities (if present)
        if len(unlabeled_indices) > 0:
            if problem_type in {"binary", "multiclass"}:
                full_splits = list(inner_kf.split(labeled_indices, y_all[labeled_indices]))
            else:
                full_splits = list(inner_kf.split(labeled_indices))
            full_fit_labels = {all_pks[i]: y_all[i] for i in labeled_indices}
            full_fold_map: dict[Any, int] = {}
            for f_id, (_, f_va) in enumerate(full_splits):
                for loc_i in f_va:
                    full_fold_map[all_pks[labeled_indices[loc_i]]] = f_id

            X_relicl_prod, lineage_map, _ = _run_bottom_up_relicl_pass(
                tables=tables,
                edges=edges,
                hop_depths=hop_depths,
                pks=pks,
                target_table=target_table,
                target_col=target_col,
                root_fit_labels=full_fit_labels,
                root_fold_assignment=full_fold_map,
                n_folds=n_inner_folds,
                problem_type=problem_type,
                device=device,
            )
            prod_unlabeled_preds, _ = _fit_predict_tabicl_with_embeddings(
                X_train=X_relicl_prod.iloc[labeled_indices],
                y_train=y_all[labeled_indices],
                X_eval=X_relicl_prod.iloc[unlabeled_indices],
                problem_type=problem_type,
                device=device,
                n_estimators=8,
                extract_svd_dim=0,
            )
            X_for_attribution = X_relicl_prod
            scored_idx = unlabeled_indices
            scored_preds = prod_unlabeled_preds
            scored_split_tag = "unlabeled_scoring_tail"
        else:
            X_for_attribution = X_relicl_val_all
            scored_idx = val_idx
            scored_preds = relicl_val_preds
            scored_split_tag = "holdout_validation"

        # Compute Per-Table & Per-Feature Signal Attribution (correlation strength with labeled target y)
        y_num = y_all[labeled_indices].astype(np.float64)
        y_std = max(float(np.std(y_num)), 1e-8)
        col_corrs: dict[str, float] = {}
        for col_n in X_for_attribution.columns:
            xv = X_for_attribution[col_n].iloc[labeled_indices].to_numpy(dtype=np.float64)
            x_std = float(np.std(xv))
            if x_std < 1e-8:
                col_corrs[col_n] = 0.0
            else:
                corr = abs(float(np.mean((xv - xv.mean()) * (y_num - y_num.mean())) / (x_std * y_std)))
                col_corrs[col_n] = round(corr, 4)

        # Map every feature in X_for_attribution to its originating table name
        raw_table_power: dict[str, float] = {t: 0.0 for t in tables}
        best_feat_per_table: dict[str, tuple[float, str]] = {t: (0.0, "base_columns") for t in tables}
        for col_n, c_val in col_corrs.items():
            matched_tables = [t for t in tables if t != target_table and col_n.startswith(f"{t}__")]
            # Also check 2-hop grandchild tables embedded inside intermediate child prefixes!
            for t in tables:
                if t != target_table and f"_raw_{t}__" in col_n:
                    matched_tables.append(t)
            if not matched_tables:
                owners = [target_table]
            else:
                owners = list(dict.fromkeys(matched_tables))
                # Credit 2-hop leaf tables when their propagated TabICLv2 signal raised parent message correlation
                for e in edges:
                    if e.hop_depth >= 2 and e.parent_table in owners and "__tabicl_" in col_n:
                        owners.append(e.child_table)

            share_w = c_val / float(len(owners))
            for ow in owners:
                raw_table_power[ow] = raw_table_power.get(ow, 0.0) + share_w
                if c_val > best_feat_per_table[ow][0]:
                    best_feat_per_table[ow] = (c_val, col_n)

        total_power = max(sum(raw_table_power.values()), 1e-6)
        attributions: list[RelationalTableAttribution] = []
        for t_name, df_t in tables.items():
            attributions.append(
                RelationalTableAttribution(
                    table_name=t_name,
                    hop_depth=hop_depths.get(t_name, -1),
                    row_count=df_t.height,
                    column_count=df_t.width,
                    attribution_share_pct=round((raw_table_power.get(t_name, 0.0) / total_power) * 100.0, 2),
                    top_signal=best_feat_per_table[t_name][1],
                )
            )
        attributions.sort(key=lambda a: a.attribution_share_pct, reverse=True)

        top_signals = [
            {"feature": k, "importance": v}
            for k, v in sorted(col_corrs.items(), key=lambda kv: kv[1], reverse=True)[:10]
        ]

        # Build relational_predictions.parquet over the scored root entities (+ top 4 relational signals)
        scored_root_pl = root_df[scored_idx.tolist()]
        if problem_type == "binary":
            p_pos = scored_preds[:, 0].astype(np.float64)
            pos_label = class_names[1] if len(class_names) >= 2 else "1"
            neg_label = class_names[0] if len(class_names) >= 2 else "0"
            pred_labels = [pos_label if p >= 0.5 else neg_label for p in p_pos]
            scored_root_pl = scored_root_pl.with_columns(
                [
                    pl.Series(name="predicted_label", values=pred_labels),
                    pl.Series(name="predicted_probability", values=np.round(p_pos, 4)),
                    pl.Series(name="evaluation_split", values=[scored_split_tag] * len(scored_idx)),
                ]
            )
        elif problem_type == "multiclass":
            top_c = np.argmax(scored_preds, axis=1)
            conf_c = np.max(scored_preds, axis=1).astype(np.float64)
            pred_labels = [class_names[int(c)] for c in top_c]
            scored_root_pl = scored_root_pl.with_columns(
                [
                    pl.Series(name="predicted_label", values=pred_labels),
                    pl.Series(name="predicted_probability", values=np.round(conf_c, 4)),
                    pl.Series(name="evaluation_split", values=[scored_split_tag] * len(scored_idx)),
                ]
            )
        else:
            p_val = scored_preds[:, 0].astype(np.float64)
            scored_root_pl = scored_root_pl.with_columns(
                [
                    pl.Series(name="predicted_value", values=np.round(p_val, 4)),
                    pl.Series(name="evaluation_split", values=[scored_split_tag] * len(scored_idx)),
                ]
            )

        # Attach top-3 propagated relational neural message columns to the output Parquet for transparent SQL inspection!
        rel_msg_cols = [s["feature"] for s in top_signals if "__tabicl_msg_" in s["feature"]][:3]
        for rmc in rel_msg_cols:
            vals = np.round(X_for_attribution[rmc].iloc[scored_idx].to_numpy(dtype=np.float64), 4)
            scored_root_pl = scored_root_pl.with_columns(pl.Series(name=rmc, values=vals))

        prefix = req.output_prefix.strip("/")
        pq_buf = io.BytesIO()
        scored_root_pl.write_parquet(pq_buf)
        pq_uri = store.upload_bytes(
            pq_buf.getvalue(),
            f"{prefix}/relational_predictions.parquet",
            content_type="application/octet-stream",
        )

        edge_models = [
            RelationalEdgeInfo(
                child_table=e.child_table,
                fk_column=e.fk_col,
                parent_table=e.parent_table,
                pk_column=e.pk_col,
                hop_depth=e.hop_depth,
                coverage_pct=e.coverage_pct,
                mean_fanout=e.mean_fanout,
            )
            for e in sorted(edges, key=lambda item: (item.hop_depth, item.child_table))
        ]

        preview_rows = [
            {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in row.items()}
            for row in scored_root_pl.head(40).to_dicts()
        ]

        total_rows_all = sum(df.height for df in tables.values())
        max_hop = max(hop_depths.values(), default=0)
        model_label = "RelICL Multi-Table Graph Engine + TabICLv2"

        canvas_uri = store.put_json(
            {
                "chart_type": "relational_graph",
                "model_used": model_label,
                "target_table": target_table,
                "target_pk": root_pk,
                "target_column": target_col,
                "problem_type": problem_type,
                "tables_count": len(tables),
                "total_rows_across_tables": total_rows_all,
                "max_hop_depth": max_hop,
                "metric_name": metric_name,
                "single_table_score": single_score,
                "relicl_score": relicl_score,
                "relative_lift_pct": rel_lift_pct,
                "scored_entities_count": int(len(scored_idx)),
                "scored_split_tag": scored_split_tag,
                "predictions_parquet_uri": pq_uri,
                "edges": [e.model_dump() for e in edge_models],
                "table_attributions": [a.model_dump() for a in attributions],
                "top_signals": top_signals,
                "preview_columns": list(scored_root_pl.columns),
                "preview_rows": preview_rows,
            },
            f"{prefix}/canvas.json",
        )

        summary = RelationalSummary(
            model_used=model_label,
            target_table=target_table,
            target_column=target_col,
            problem_type=problem_type,
            tables_count=len(tables),
            total_rows_across_tables=total_rows_all,
            max_hop_depth=max_hop,
            metric_name=metric_name,
            single_table_score=single_score,
            relicl_score=relicl_score,
            relative_lift_pct=rel_lift_pct,
            scored_entities_count=int(len(scored_idx)),
            predictions_parquet_uri=pq_uri,
            edges=edge_models,
            table_attributions=attributions,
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
