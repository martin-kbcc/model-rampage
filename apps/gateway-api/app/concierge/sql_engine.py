from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
import io
import math
import re
import time
from typing import Any

import duckdb
import polars as pl
from pydantic import BaseModel, Field

from rampage_contracts import ArtifactStore

ALLOWED_FIRST_KEYWORDS = {"SELECT", "WITH", "DESCRIBE", "SHOW", "SUMMARIZE", "EXPLAIN"}
FORBIDDEN_PATTERNS = re.compile(
    r"\b(COPY|ATTACH|DETACH|INSTALL|LOAD|PRAGMA|SET|RESET|CALL|EXPORT|IMPORT|"
    r"INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|REPLACE|MERGE)\b",
    re.IGNORECASE,
)


class SqlQueryResult(BaseModel):
    sql_executed: str
    available_tables: list[str]
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count_returned: int = 0
    truncated: bool = False
    execution_time_ms: float = 0.0


def _read_polars_table(store: ArtifactStore, uri: str) -> pl.DataFrame:
    raw = store.download_bytes(uri)
    if uri.lower().endswith(".parquet"):
        return pl.read_parquet(io.BytesIO(raw))
    if uri.lower().endswith(".csv"):
        return pl.read_csv(io.BytesIO(raw), infer_schema_length=5000, try_parse_dates=True)
    raise ValueError(f"SQL engine expects .csv or .parquet artifact, got: {uri}")


def _json_safe(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, float):
        return None if (math.isnan(val) or math.isinf(val)) else round(val, 6)
    if isinstance(val, Decimal):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else round(f, 6)
    if isinstance(val, (datetime, date)):
        return val.isoformat()
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, list):
        return [_json_safe(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _json_safe(v) for k, v in val.items()}
    return val


def validate_readonly_sql(sql_query: str) -> str:
    clean = sql_query.strip()
    while clean.endswith(";"):
        clean = clean[:-1].rstrip()
    if not clean:
        raise ValueError("SQL query cannot be empty.")

    # Strip single-quoted string literals before checking for semicolons or DDL/DML keywords
    unquoted = re.sub(r"'([^']|'')*'", "''", clean)
    if ";" in unquoted:
        raise ValueError("Only a single read-only SQL statement is permitted per call.")

    first_token = unquoted.split(None, 1)[0].upper()
    if first_token not in ALLOWED_FIRST_KEYWORDS:
        raise ValueError(
            f"Disallowed SQL statement '{first_token}'. Only SELECT, WITH, DESCRIBE, or SUMMARIZE are allowed."
        )

    bad_match = FORBIDDEN_PATTERNS.search(unquoted)
    if bad_match:
        raise ValueError(f"Forbidden SQL keyword '{bad_match.group(0)}' in read-only mode.")

    return clean


def execute_readonly_duckdb_sql(
    store: ArtifactStore,
    sql_query: str,
    dataset_uri: str,
    predictions_uri: str | None = None,
    max_rows: int = 50,
) -> SqlQueryResult:
    t0 = time.perf_counter()
    clean_sql = validate_readonly_sql(sql_query)
    row_cap = max(1, min(int(max_rows), 200))

    dataset_arrow = _read_polars_table(store, dataset_uri).to_arrow()
    predictions_arrow = (
        _read_polars_table(store, predictions_uri).to_arrow() if predictions_uri else None
    )

    con = duckdb.connect(database=":memory:")
    try:
        available_tables = ["dataset"]
        con.register("_raw_dataset", dataset_arrow)
        con.execute("CREATE TEMP TABLE dataset AS SELECT * FROM _raw_dataset;")
        con.unregister("_raw_dataset")

        if predictions_arrow is not None:
            con.register("_raw_predictions", predictions_arrow)
            con.execute("CREATE TEMP TABLE predictions AS SELECT * FROM _raw_predictions;")
            con.unregister("_raw_predictions")
            available_tables.append("predictions")
        elif "/runs/" in dataset_uri.lower() and dataset_uri.lower().endswith(".parquet"):
            con.execute("CREATE TEMP VIEW predictions AS SELECT * FROM dataset;")
            available_tables.append("predictions")

        con.execute("SET memory_limit = '512MB';")
        con.execute("SET threads = 2;")
        for stmt in (
            "SET autoload_known_extensions = false;",
            "SET autoinstall_known_extensions = false;",
        ):
            try:
                con.execute(stmt)
            except duckdb.Error:
                pass
        con.execute("SET enable_external_access = false;")
        con.execute("SET lock_configuration = true;")

        rel = con.execute(clean_sql)
        col_names = [desc[0] for desc in (rel.description or [])]
        fetched = rel.fetchmany(row_cap + 1)
        truncated = len(fetched) > row_cap
        rows_slice = fetched[:row_cap]

        records = [
            {col_names[idx]: _json_safe(val) for idx, val in enumerate(row)}
            for row in rows_slice
        ]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return SqlQueryResult(
            sql_executed=clean_sql,
            available_tables=available_tables,
            columns=col_names,
            rows=records,
            row_count_returned=len(records),
            truncated=truncated,
            execution_time_ms=elapsed_ms,
        )
    finally:
        con.close()
