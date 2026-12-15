from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from typing import Any
import uuid
import zipfile

import asyncpg
import duckdb
import numpy as np
from PIL import Image
import polars as pl

from app.concierge.tools import DatasetProfile, profile_tabular_artifact
from app.db import _normalize_dsn
from rampage_contracts import ArtifactStore

_SCHEMA_READY = False

CATALOG_DDL = """
CREATE TABLE IF NOT EXISTS datasets (
    dataset_id TEXT PRIMARY KEY,
    slug TEXT UNIQUE NOT NULL,
    display_name TEXT NOT NULL,
    modality TEXT NOT NULL,
    active_version INT NOT NULL DEFAULT 1,
    active_uri TEXT NOT NULL,
    filename TEXT NOT NULL,
    byte_size BIGINT NOT NULL DEFAULT 0,
    content_sha256 TEXT NOT NULL DEFAULT '',
    storage_provider TEXT NOT NULL DEFAULT 'rustfs_local',
    description TEXT NOT NULL DEFAULT '',
    business_rules TEXT NOT NULL DEFAULT '',
    default_target TEXT,
    column_glossary_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    tags_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    profile_json JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS dataset_versions (
    version_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL REFERENCES datasets(dataset_id) ON DELETE CASCADE,
    version_num INT NOT NULL,
    artifact_uri TEXT NOT NULL,
    filename TEXT NOT NULL,
    byte_size BIGINT NOT NULL DEFAULT 0,
    content_sha256 TEXT NOT NULL DEFAULT '',
    row_count INT NOT NULL DEFAULT 0,
    column_count INT NOT NULL DEFAULT 0,
    profile_json JSONB,
    notes TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE(dataset_id, version_num)
);

CREATE INDEX IF NOT EXISTS idx_datasets_updated_at ON datasets(updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_datasets_active_uri ON datasets(active_uri);
CREATE INDEX IF NOT EXISTS idx_dataset_versions_uri ON dataset_versions(artifact_uri);
"""


def slugify_dataset_name(raw: str) -> str:
    stem = Path(raw).stem if "." in raw else raw
    stem = re.sub(r"^[0-9a-f]{12}_", "", stem.strip().lower())
    clean = re.sub(r"[^a-z0-9_]+", "_", stem).strip("_")
    return clean or f"dataset_{uuid.uuid4().hex[:6]}"


async def _connect_pg() -> asyncpg.Connection:
    dsn = _normalize_dsn()
    return await asyncpg.connect(dsn)


async def ensure_catalog_tables() -> None:
    global _SCHEMA_READY
    if _SCHEMA_READY:
        return
    conn = await _connect_pg()
    try:
        await conn.execute(CATALOG_DDL)
        _SCHEMA_READY = True
    finally:
        await conn.close()


def _decode_jsonb(val: Any, fallback: Any) -> Any:
    if val is None:
        return fallback
    if isinstance(val, (dict, list)):
        return val
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:
            return fallback
    return fallback


def _row_to_dataset_dict(row: asyncpg.Record) -> dict[str, Any]:
    return {
        "dataset_id": row["dataset_id"],
        "slug": row["slug"],
        "display_name": row["display_name"],
        "modality": row["modality"],
        "active_version": int(row["active_version"]),
        "active_uri": row["active_uri"],
        "filename": row["filename"],
        "byte_size": int(row["byte_size"]),
        "content_sha256": row["content_sha256"],
        "storage_provider": row["storage_provider"],
        "description": row["description"] or "",
        "business_rules": row["business_rules"] or "",
        "default_target": row["default_target"],
        "column_glossary": _decode_jsonb(row["column_glossary_json"], {}),
        "tags": _decode_jsonb(row["tags_json"], []),
        "profile": _decode_jsonb(row["profile_json"], None),
        "created_at": row["created_at"].isoformat() if row["created_at"] else "",
        "updated_at": row["updated_at"].isoformat() if row["updated_at"] else "",
    }


def _row_to_version_dict(row: asyncpg.Record) -> dict[str, Any]:
    return {
        "version_id": row["version_id"],
        "dataset_id": row["dataset_id"],
        "version_num": int(row["version_num"]),
        "artifact_uri": row["artifact_uri"],
        "filename": row["filename"],
        "byte_size": int(row["byte_size"]),
        "content_sha256": row["content_sha256"],
        "row_count": int(row["row_count"]),
        "column_count": int(row["column_count"]),
        "profile": _decode_jsonb(row["profile_json"], None),
        "notes": row["notes"] or "",
        "created_at": row["created_at"].isoformat() if row["created_at"] else "",
    }


async def _ensure_unique_slug(conn: asyncpg.Connection, base_slug: str, exclude_id: str | None = None) -> str:
    candidate = slugify_dataset_name(base_slug)
    suffix = 1
    while True:
        if exclude_id:
            exists = await conn.fetchval(
                "SELECT 1 FROM datasets WHERE slug = $1 AND dataset_id <> $2",
                candidate,
                exclude_id,
            )
        else:
            exists = await conn.fetchval("SELECT 1 FROM datasets WHERE slug = $1", candidate)
        if not exists:
            return candidate
        suffix += 1
        candidate = f"{slugify_dataset_name(base_slug)}_{suffix}"


async def register_catalog_dataset_bytes(
    store: ArtifactStore,
    *,
    raw_bytes: bytes,
    filename: str,
    content_type: str = "application/octet-stream",
    display_name: str | None = None,
    slug: str | None = None,
    description: str = "",
    business_rules: str = "",
    default_target: str | None = None,
    column_glossary: dict[str, str] | None = None,
    tags: list[str] | None = None,
    version_notes: str = "Initial v1 ingestion",
) -> dict[str, Any]:
    await ensure_catalog_tables()
    store.ensure_bucket()

    dataset_id = f"ds_{uuid.uuid4().hex[:10]}"
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    byte_size = len(raw_bytes)
    backend = store.storage_backend_info()

    conn = await _connect_pg()
    try:
        final_slug = await _ensure_unique_slug(conn, slug or display_name or filename)
        clean_fname = Path(filename).name
        s3_key = f"datasets/{final_slug}/v1/{clean_fname}"
        uri = store.upload_bytes(raw_bytes, s3_key, content_type=content_type)

        profile: DatasetProfile | None = None
        try:
            profile = profile_tabular_artifact(store, uri)
        except Exception:
            profile = None

        modality = profile.suggested_domain if profile else "tabular"
        inferred_target = default_target
        if not inferred_target and profile and getattr(profile, "target_candidates", None):
            cands = profile.target_candidates
            if cands:
                inferred_target = cands[0].column

        prof_dict = profile.model_dump() if profile else None
        row_cnt = int(profile.row_count) if profile else 0
        col_cnt = int(profile.column_count) if profile else 0
        title = (display_name or Path(filename).stem).strip() or final_slug

        await conn.execute(
            """
            INSERT INTO datasets (
                dataset_id, slug, display_name, modality, active_version, active_uri,
                filename, byte_size, content_sha256, storage_provider, description,
                business_rules, default_target, column_glossary_json, tags_json, profile_json
            ) VALUES (
                $1, $2, $3, $4, 1, $5,
                $6, $7, $8, $9, $10,
                $11, $12, $13::jsonb, $14::jsonb, $15::jsonb
            )
            """,
            dataset_id,
            final_slug,
            title,
            modality,
            uri,
            clean_fname,
            byte_size,
            sha256,
            backend["provider_id"],
            description.strip(),
            business_rules.strip(),
            inferred_target,
            json.dumps(column_glossary or {}),
            json.dumps(tags or []),
            json.dumps(prof_dict) if prof_dict is not None else None,
        )

        await conn.execute(
            """
            INSERT INTO dataset_versions (
                version_id, dataset_id, version_num, artifact_uri, filename,
                byte_size, content_sha256, row_count, column_count, profile_json, notes
            ) VALUES (
                $1, $2, 1, $3, $4,
                $5, $6, $7, $8, $9::jsonb, $10
            )
            """,
            f"ver_{uuid.uuid4().hex[:10]}",
            dataset_id,
            uri,
            clean_fname,
            byte_size,
            sha256,
            row_cnt,
            col_cnt,
            json.dumps(prof_dict) if prof_dict is not None else None,
            version_notes,
        )

        row = await conn.fetchrow("SELECT * FROM datasets WHERE dataset_id = $1", dataset_id)
        assert row is not None
        return _row_to_dataset_dict(row)
    finally:
        await conn.close()


async def register_existing_uri_in_catalog(
    store: ArtifactStore,
    *,
    artifact_uri: str,
    filename: str | None = None,
    display_name: str | None = None,
    slug: str | None = None,
    description: str = "",
    business_rules: str = "",
    default_target: str | None = None,
    column_glossary: dict[str, str] | None = None,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    await ensure_catalog_tables()
    raw_bytes = store.download_bytes(artifact_uri)
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    byte_size = len(raw_bytes)
    clean_fname = filename or Path(artifact_uri.split("?", 1)[0]).name
    backend = store.storage_backend_info()

    profile: DatasetProfile | None = None
    try:
        profile = profile_tabular_artifact(store, artifact_uri)
    except Exception:
        profile = None

    modality = profile.suggested_domain if profile else "tabular"
    prof_dict = profile.model_dump() if profile else None
    dataset_id = f"ds_{uuid.uuid4().hex[:10]}"

    conn = await _connect_pg()
    try:
        final_slug = await _ensure_unique_slug(conn, slug or display_name or clean_fname)
        title = (display_name or Path(clean_fname).stem).strip() or final_slug

        await conn.execute(
            """
            INSERT INTO datasets (
                dataset_id, slug, display_name, modality, active_version, active_uri,
                filename, byte_size, content_sha256, storage_provider, description,
                business_rules, default_target, column_glossary_json, tags_json, profile_json
            ) VALUES (
                $1, $2, $3, $4, 1, $5,
                $6, $7, $8, $9, $10,
                $11, $12, $13::jsonb, $14::jsonb, $15::jsonb
            )
            """,
            dataset_id,
            final_slug,
            title,
            modality,
            artifact_uri,
            clean_fname,
            byte_size,
            sha256,
            backend["provider_id"],
            description.strip(),
            business_rules.strip(),
            default_target,
            json.dumps(column_glossary or {}),
            json.dumps(tags or []),
            json.dumps(prof_dict) if prof_dict is not None else None,
        )
        await conn.execute(
            """
            INSERT INTO dataset_versions (
                version_id, dataset_id, version_num, artifact_uri, filename,
                byte_size, content_sha256, row_count, column_count, profile_json, notes
            ) VALUES ($1, $2, 1, $3, $4, $5, $6, $7, $8, $9::jsonb, $10)
            """,
            f"ver_{uuid.uuid4().hex[:10]}",
            dataset_id,
            artifact_uri,
            clean_fname,
            byte_size,
            sha256,
            int(profile.row_count) if profile else 0,
            int(profile.column_count) if profile else 0,
            json.dumps(prof_dict) if prof_dict is not None else None,
            "Registered direct S3/R2 multipart URI",
        )
        row = await conn.fetchrow("SELECT * FROM datasets WHERE dataset_id = $1", dataset_id)
        assert row is not None
        return _row_to_dataset_dict(row)
    finally:
        await conn.close()


async def add_dataset_version_bytes(
    store: ArtifactStore,
    *,
    dataset_id: str,
    raw_bytes: bytes,
    filename: str,
    content_type: str = "application/octet-stream",
    notes: str = "",
) -> dict[str, Any]:
    await ensure_catalog_tables()
    conn = await _connect_pg()
    try:
        ds_row = await conn.fetchrow("SELECT * FROM datasets WHERE dataset_id = $1", dataset_id)
        if not ds_row:
            raise KeyError(f"Dataset '{dataset_id}' not found.")

        max_v = await conn.fetchval(
            "SELECT COALESCE(MAX(version_num), 0) FROM dataset_versions WHERE dataset_id = $1",
            dataset_id,
        )
        next_v = int(max_v) + 1
        clean_fname = Path(filename).name
        s3_key = f"datasets/{ds_row['slug']}/v{next_v}/{clean_fname}"
        uri = store.upload_bytes(raw_bytes, s3_key, content_type=content_type)

        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        byte_size = len(raw_bytes)
        profile: DatasetProfile | None = None
        try:
            profile = profile_tabular_artifact(store, uri)
        except Exception:
            profile = None

        prof_dict = profile.model_dump() if profile else None
        modality = profile.suggested_domain if profile else ds_row["modality"]

        await conn.execute(
            """
            INSERT INTO dataset_versions (
                version_id, dataset_id, version_num, artifact_uri, filename,
                byte_size, content_sha256, row_count, column_count, profile_json, notes
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10::jsonb, $11)
            """,
            f"ver_{uuid.uuid4().hex[:10]}",
            dataset_id,
            next_v,
            uri,
            clean_fname,
            byte_size,
            sha256,
            int(profile.row_count) if profile else 0,
            int(profile.column_count) if profile else 0,
            json.dumps(prof_dict) if prof_dict is not None else None,
            notes or f"Uploaded v{next_v}",
        )

        await conn.execute(
            """
            UPDATE datasets
            SET active_version = $2,
                active_uri = $3,
                filename = $4,
                byte_size = $5,
                content_sha256 = $6,
                modality = $7,
                profile_json = $8::jsonb,
                updated_at = NOW()
            WHERE dataset_id = $1
            """,
            dataset_id,
            next_v,
            uri,
            clean_fname,
            byte_size,
            sha256,
            modality,
            json.dumps(prof_dict) if prof_dict is not None else None,
        )
        updated = await conn.fetchrow("SELECT * FROM datasets WHERE dataset_id = $1", dataset_id)
        assert updated is not None
        return _row_to_dataset_dict(updated)
    finally:
        await conn.close()


async def list_catalog_datasets(
    *,
    search: str | None = None,
    modality: str | None = None,
) -> list[dict[str, Any]]:
    await ensure_catalog_tables()
    conn = await _connect_pg()
    try:
        clauses: list[str] = []
        args: list[Any] = []
        if modality and modality != "ALL":
            args.append(modality)
            clauses.append(f"modality = ${len(args)}")
        if search and search.strip():
            args.append(f"%{search.strip().lower()}%")
            idx = len(args)
            clauses.append(
                f"(LOWER(display_name) LIKE ${idx} OR LOWER(slug) LIKE ${idx} OR LOWER(description) LIKE ${idx} OR LOWER(filename) LIKE ${idx})"
            )
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = await conn.fetch(f"SELECT * FROM datasets {where_sql} ORDER BY updated_at DESC", *args)
        return [_row_to_dataset_dict(r) for r in rows]
    finally:
        await conn.close()


async def get_catalog_dataset_detail(dataset_id_or_slug: str) -> dict[str, Any] | None:
    await ensure_catalog_tables()
    conn = await _connect_pg()
    try:
        row = await conn.fetchrow(
            "SELECT * FROM datasets WHERE dataset_id = $1 OR slug = $1",
            dataset_id_or_slug,
        )
        if not row:
            return None
        ds = _row_to_dataset_dict(row)
        v_rows = await conn.fetch(
            "SELECT * FROM dataset_versions WHERE dataset_id = $1 ORDER BY version_num DESC",
            ds["dataset_id"],
        )
        ds["versions"] = [_row_to_version_dict(vr) for vr in v_rows]
        return ds
    finally:
        await conn.close()


async def update_catalog_dataset_metadata(
    dataset_id: str,
    patch: dict[str, Any],
) -> dict[str, Any]:
    await ensure_catalog_tables()
    conn = await _connect_pg()
    try:
        cur = await conn.fetchrow("SELECT * FROM datasets WHERE dataset_id = $1", dataset_id)
        if not cur:
            raise KeyError(f"Dataset '{dataset_id}' not found.")

        new_name = str(patch.get("display_name") if patch.get("display_name") is not None else cur["display_name"]).strip()
        new_slug = cur["slug"]
        if patch.get("slug") and slugify_dataset_name(str(patch["slug"])) != cur["slug"]:
            new_slug = await _ensure_unique_slug(conn, str(patch["slug"]), exclude_id=dataset_id)

        new_desc = str(patch["description"]) if patch.get("description") is not None else cur["description"]
        new_rules = str(patch["business_rules"]) if patch.get("business_rules") is not None else cur["business_rules"]
        new_target = patch["default_target"] if "default_target" in patch else cur["default_target"]
        new_glossary = (
            patch["column_glossary"]
            if isinstance(patch.get("column_glossary"), dict)
            else _decode_jsonb(cur["column_glossary_json"], {})
        )
        new_tags = (
            patch["tags"]
            if isinstance(patch.get("tags"), list)
            else _decode_jsonb(cur["tags_json"], [])
        )

        active_ver = int(cur["active_version"])
        active_uri = cur["active_uri"]
        active_fname = cur["filename"]
        active_bytes = int(cur["byte_size"])
        active_sha = cur["content_sha256"]
        active_prof = _decode_jsonb(cur["profile_json"], None)

        if patch.get("active_version") is not None:
            target_v = int(patch["active_version"])
            vr = await conn.fetchrow(
                "SELECT * FROM dataset_versions WHERE dataset_id = $1 AND version_num = $2",
                dataset_id,
                target_v,
            )
            if vr:
                active_ver = target_v
                active_uri = vr["artifact_uri"]
                active_fname = vr["filename"]
                active_bytes = int(vr["byte_size"])
                active_sha = vr["content_sha256"]
                active_prof = _decode_jsonb(vr["profile_json"], active_prof)

        await conn.execute(
            """
            UPDATE datasets
            SET display_name = $2,
                slug = $3,
                description = $4,
                business_rules = $5,
                default_target = $6,
                column_glossary_json = $7::jsonb,
                tags_json = $8::jsonb,
                active_version = $9,
                active_uri = $10,
                filename = $11,
                byte_size = $12,
                content_sha256 = $13,
                profile_json = $14::jsonb,
                updated_at = NOW()
            WHERE dataset_id = $1
            """,
            dataset_id,
            new_name,
            new_slug,
            new_desc,
            new_rules,
            new_target,
            json.dumps(new_glossary),
            json.dumps(new_tags),
            active_ver,
            active_uri,
            active_fname,
            active_bytes,
            active_sha,
            json.dumps(active_prof) if active_prof is not None else None,
        )
    finally:
        await conn.close()

    detail = await get_catalog_dataset_detail(dataset_id)
    assert detail is not None
    return detail


async def delete_catalog_dataset(
    store: ArtifactStore,
    dataset_id: str,
    *,
    purge_storage: bool = True,
) -> dict[str, Any]:
    await ensure_catalog_tables()
    conn = await _connect_pg()
    try:
        cur = await conn.fetchrow("SELECT * FROM datasets WHERE dataset_id = $1", dataset_id)
        if not cur:
            raise KeyError(f"Dataset '{dataset_id}' not found.")
        v_rows = await conn.fetch(
            "SELECT artifact_uri FROM dataset_versions WHERE dataset_id = $1",
            dataset_id,
        )
        await conn.execute("DELETE FROM datasets WHERE dataset_id = $1", dataset_id)
    finally:
        await conn.close()

    purged_uris: list[str] = []
    if purge_storage:
        for vr in v_rows:
            u = vr["artifact_uri"]
            try:
                store.delete_artifact(u)
                purged_uris.append(u)
            except Exception:
                pass
    return {"deleted_dataset_id": dataset_id, "purged_objects": len(purged_uris)}


def build_multimodal_preview(store: ArtifactStore, ds: dict[str, Any]) -> dict[str, Any]:
    uri = ds["active_uri"]
    raw = store.download_bytes(uri)
    lower = ds["filename"].lower()

    if lower.endswith((".csv", ".parquet")):
        df = (
            pl.read_parquet(io.BytesIO(raw))
            if lower.endswith(".parquet")
            else pl.read_csv(io.BytesIO(raw), infer_schema_length=2000, try_parse_dates=True)
        )
        con = duckdb.connect(":memory:")
        con.register("tbl", df.to_arrow())
        cur = con.execute("SELECT * FROM tbl LIMIT 25")
        col_names = [desc[0] for desc in cur.description]
        raw_rows = cur.fetchall()
        con.close()
        rows = [
            {
                col_names[i]: (val.isoformat() if hasattr(val, "isoformat") else val)
                for i, val in enumerate(r)
            }
            for r in raw_rows
        ]
        return {
            "preview_kind": "tabular",
            "total_rows": df.height,
            "columns": [{"name": k, "dtype": str(v)} for k, v in df.schema.items()],
            "rows": rows,
        }

    if lower.endswith((".zip", ".sqlite", ".db")):
        tables_summary: list[dict[str, Any]] = []
        if lower.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(raw), mode="r") as zf:
                for member in sorted(zf.namelist()):
                    if member.endswith("/") or Path(member).name.startswith("."):
                        continue
                    ext = Path(member).suffix.lower()
                    if ext not in {".csv", ".parquet"}:
                        continue
                    mb = zf.read(member)
                    df_m = pl.read_parquet(io.BytesIO(mb)) if ext == ".parquet" else pl.read_csv(io.BytesIO(mb), try_parse_dates=True)
                    tables_summary.append(
                        {
                            "table_name": Path(member).stem,
                            "row_count": df_m.height,
                            "columns": list(df_m.columns),
                            "sample_rows": df_m.head(5).to_dicts(),
                        }
                    )
        else:
            ext_db = "." + lower.rsplit(".", 1)[-1]
            with tempfile.NamedTemporaryFile(suffix=ext_db) as tmp:
                tmp.write(raw)
                tmp.flush()
                conn = sqlite3.connect(tmp.name)
                try:
                    names = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()]
                    for tn in names:
                        cnt = int(conn.execute(f'SELECT COUNT(*) FROM "{tn}"').fetchone()[0])
                        cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{tn}")').fetchall()]
                        cur = conn.execute(f'SELECT * FROM "{tn}" LIMIT 5')
                        s_rows = [dict(zip(cols, r)) for r in cur.fetchall()]
                        tables_summary.append(
                            {
                                "table_name": tn,
                                "row_count": cnt,
                                "columns": cols,
                                "sample_rows": s_rows,
                            }
                        )
                finally:
                    conn.close()
        if lower.endswith(".zip") and not tables_summary:
            file_entries: list[dict[str, Any]] = []
            with zipfile.ZipFile(io.BytesIO(raw), mode="r") as zf:
                for info in zf.infolist():
                    if info.is_dir() or "/__MACOSX" in info.filename or Path(info.filename).name.startswith("."):
                        continue
                    file_entries.append({"filename": Path(info.filename).name, "byte_size": info.file_size})
            return {"preview_kind": "batch_archive", "total_files": len(file_entries), "files": file_entries[:40]}
        return {"preview_kind": "relational", "tables": tables_summary}

    if lower.endswith((".tif", ".tiff", ".npz", ".npy")):
        import tifffile

        if lower.endswith((".tif", ".tiff")):
            arr = tifffile.imread(io.BytesIO(raw))
        elif lower.endswith(".npz"):
            npz = np.load(io.BytesIO(raw))
            arr = npz[next(iter(npz.files))]
        else:
            arr = np.load(io.BytesIO(raw))

        arr_f = np.asarray(arr, dtype=np.float32)
        if arr_f.ndim == 4 and arr_f.shape[1] == 6:
            last_pass = arr_f[-1]  # (6, H, W)
        elif arr_f.ndim == 4 and arr_f.shape[0] == 6:
            last_pass = arr_f[:, -1]
        elif arr_f.ndim == 3 and arr_f.shape[0] >= 6:
            last_pass = arr_f[:6]
        else:
            last_pass = None

        thumb_uri = None
        band_stats: list[dict[str, Any]] = []
        if last_pass is not None:
            b_labels = ["B02 Blue", "B03 Green", "B04 Red", "B8A Narrow NIR", "B11 SWIR1", "B12 SWIR2"]
            for bi, bl in enumerate(b_labels):
                plane = last_pass[bi]
                band_stats.append(
                    {
                        "band": bl,
                        "min": round(float(plane.min()), 1),
                        "median": round(float(np.median(plane)), 1),
                        "max": round(float(plane.max()), 1),
                    }
                )
            # Render quick SWIR/NIR false-color preview PNG
            chans = []
            for bi in (5, 3, 2):
                pl_b = last_pass[bi]
                lo = float(np.percentile(pl_b, 1.0))
                hi = max(lo + 250.0, float(np.percentile(pl_b, 99.0)))
                chans.append((((np.clip((pl_b - lo) / (hi - lo), 0.0, 1.0)) ** 0.85) * 255.0).round().astype(np.uint8))
            buf = io.BytesIO()
            Image.fromarray(np.stack(chans, axis=-1), mode="RGB").save(buf, format="PNG")
            thumb_uri = store.upload_bytes(
                buf.getvalue(),
                f"datasets/{ds['slug']}/_preview_swir.png",
                content_type="image/png",
            )
        return {
            "preview_kind": "eo_spectral",
            "tensor_shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "band_stats": band_stats,
            "preview_image_uri": thumb_uri,
        }

    if lower.endswith((".md", ".markdown", ".txt", ".rst")):
        return {
            "preview_kind": "text",
            "filename": ds["filename"],
            "byte_size": len(raw),
            "text_preview": raw[:4000].decode("utf-8", errors="replace"),
        }

    if lower.endswith((".mp4", ".mov", ".avi", ".mkv", ".webm")):
        return {
            "preview_kind": "video",
            "filename": ds["filename"],
            "byte_size": len(raw),
            "video_uri": uri,
        }

    if lower.endswith((".wav", ".flac", ".ogg", ".mp3", ".m4a")):
        return {
            "preview_kind": "audio",
            "filename": ds["filename"],
            "byte_size": len(raw),
            "audio_uri": uri,
        }

    if lower.endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp")):
        img = Image.open(io.BytesIO(raw))
        return {
            "preview_kind": "image",
            "width": img.size[0],
            "height": img.size[1],
            "mode": img.mode,
            "preview_image_uri": uri,
        }

    return {
        "preview_kind": "document",
        "byte_size": len(raw),
        "filename": ds["filename"],
    }


def format_semantic_context_block(ds: dict[str, Any]) -> str:
    lines = [
        "=== DATA HUB SEMANTIC CATALOG CONTEXT (AUTHORITATIVE USER METADATA) ===",
        f"- Dataset: {ds['display_name']} (@{ds['slug']}, active version v{ds['active_version']})",
        f"- Artifact URI: {ds['active_uri']} | Modality: {ds['modality']}",
    ]
    if ds.get("default_target"):
        lines.append(f"- Preferred Target Column: {ds['default_target']}")
    if ds.get("description"):
        lines.append(f"- Business Description: {ds['description']}")
    if ds.get("business_rules"):
        lines.append(f"- Mandatory Business Rules & Domain Caveats: {ds['business_rules']}")
    glossary = ds.get("column_glossary") or {}
    if isinstance(glossary, dict) and glossary:
        g_items = "; ".join(f"{k}: {v}" for k, v in list(glossary.items())[:25])
        lines.append(f"- Column Glossary: {g_items}")
    lines.append("=======================================================================")
    return "\n".join(lines)


async def resolve_catalog_dataset_for_turn(
    message: str,
    artifact_uri: str | None,
) -> tuple[str | None, dict[str, Any] | None]:
    """
    1. Checks for explicit @slug mention in user message (e.g. 'Analyze @fintech_snowflake').
    2. Otherwise checks if `artifact_uri` belongs to a cataloged dataset or dataset_version.
    Returns `(resolved_artifact_uri, catalog_dataset_dict_or_None)`.
    """
    await ensure_catalog_tables()
    mentions = re.findall(r"(?:^|\s)@([a-zA-Z0-9_]{2,64})\b", message or "")

    conn = await _connect_pg()
    try:
        for m_slug in mentions:
            row = await conn.fetchrow(
                "SELECT * FROM datasets WHERE slug = $1",
                m_slug.lower(),
            )
            if row:
                ds = _row_to_dataset_dict(row)
                return (artifact_uri or ds["active_uri"]), ds

        if artifact_uri:
            row = await conn.fetchrow(
                """
                SELECT d.* FROM datasets d
                LEFT JOIN dataset_versions dv ON dv.dataset_id = d.dataset_id
                WHERE d.active_uri = $1 OR dv.artifact_uri = $1
                ORDER BY d.updated_at DESC
                LIMIT 1
                """,
                artifact_uri,
            )
            if row:
                return artifact_uri, _row_to_dataset_dict(row)
    finally:
        await conn.close()

    return artifact_uri, None


async def get_catalog_dataset_by_slug(slug_or_id: str) -> dict | None:
    clean = str(slug_or_id or "").strip().lstrip("@")
    if not clean:
        return None
    for lister_name in ('list_catalog_datasets',):
        lfn = globals().get(lister_name)
        if callable(lfn):
            items = await lfn()
            for item in (items or []):
                if isinstance(item, dict) and (
                    item.get("slug") == clean or item.get("dataset_id") == clean
                ):
                    return item
    for getter_name in ('get_catalog_dataset_detail',):
        gfn = globals().get(getter_name)
        if callable(gfn) and gfn is not get_catalog_dataset_by_slug:
            try:
                res = await gfn(clean)
                if isinstance(res, dict) and res.get("active_uri"):
                    return res
            except Exception:
                pass
    return None


def _install_catalog_tenancy_wrappers() -> None:
    from contextvars import ContextVar
    import functools
    import inspect as _cinsp
    import re as _cre
    from app.tenancy import decode_tenant_slug, encode_tenant_slug, get_current_tenant
    from rampage_contracts.tenancy import TenantAccessDeniedError

    g = globals()
    if g.get("_CATALOG_TENANCY_WRAPPED"):
        return

    _DEPTH: ContextVar[int] = ContextVar("rampage_catalog_wrap_depth", default=0)

    def _clean_item(item: dict) -> tuple[dict, bool]:
        if not isinstance(item, dict) or "slug" not in item:
            return item, True
        clean_s, allowed = decode_tenant_slug(str(item.get("slug") or ""))
        if not allowed:
            return item, False
        out = dict(item)
        out["slug"] = clean_s
        return out, True

    orig_detail_fn = g.get("get_catalog_dataset_detail")

    for fname, fn in list(g.items()):
        if fname.startswith("_") or fname == "get_catalog_dataset_by_slug":
            continue
        if not _cinsp.iscoroutinefunction(fn):
            continue
        sig = _cinsp.signature(fn)
        params = list(sig.parameters.keys())

        if fname == "get_catalog_dataset_detail":
            def _wrap_detail(orig_fn):
                @functools.wraps(orig_fn)
                async def _detail(dataset_id_or_slug: str):
                    if _DEPTH.get() > 0:
                        return await orig_fn(dataset_id_or_slug)
                    tok = _DEPTH.set(1)
                    try:
                        res = await orig_fn(dataset_id_or_slug)
                        if res is None and get_current_tenant().edition == "cloud" and dataset_id_or_slug:
                            res = await orig_fn(encode_tenant_slug(dataset_id_or_slug))
                    finally:
                        _DEPTH.reset(tok)
                    if isinstance(res, dict):
                        cleaned, ok = _clean_item(res)
                        if not ok:
                            raise TenantAccessDeniedError("Cross-tenant access denied: dataset belongs to another user.")
                        return cleaned
                    return res
                return _detail
            g[fname] = _wrap_detail(fn)

        elif fname == "resolve_catalog_dataset_for_turn":
            def _wrap_resolve(orig_fn):
                @functools.wraps(orig_fn)
                async def _resolve(message: str, artifact_uri: str | None):
                    if _DEPTH.get() > 0:
                        return await orig_fn(message, artifact_uri)
                    lookup_msg = message or ""
                    if get_current_tenant().edition == "cloud" and "@" in lookup_msg:
                        def _enc_m(m):
                            lead = m.group(1)
                            s_raw = m.group(2)
                            return f"{lead}@{encode_tenant_slug(s_raw)}"
                        lookup_msg = _cre.sub(r"(^|\s)@([a-zA-Z0-9_]{2,64})\b", _enc_m, lookup_msg)
                    tok = _DEPTH.set(1)
                    try:
                        r_uri, r_ds = await orig_fn(lookup_msg, artifact_uri)
                    finally:
                        _DEPTH.reset(tok)
                    if isinstance(r_ds, dict):
                        cleaned, ok = _clean_item(r_ds)
                        if not ok:
                            return artifact_uri, None
                        return r_uri, cleaned
                    return r_uri, r_ds
                return _resolve
            g[fname] = _wrap_resolve(fn)

        elif "list" in fname.lower() and "version" not in fname.lower():
            def _wrap_list(orig_fn):
                @functools.wraps(orig_fn)
                async def _listed(*args, **kwargs):
                    if _DEPTH.get() > 0:
                        return await orig_fn(*args, **kwargs)
                    tok = _DEPTH.set(1)
                    try:
                        rows = await orig_fn(*args, **kwargs)
                    finally:
                        _DEPTH.reset(tok)
                    if not isinstance(rows, list):
                        return rows
                    filtered = []
                    for r in rows:
                        cleaned, ok = _clean_item(r)
                        if ok:
                            filtered.append(cleaned)
                    return filtered
                return _listed
            g[fname] = _wrap_list(fn)

        elif "slug" in params:
            def _wrap_slug_fn(orig_fn, p_sig):
                @functools.wraps(orig_fn)
                async def _with_slug(*args, **kwargs):
                    if _DEPTH.get() > 0:
                        return await orig_fn(*args, **kwargs)
                    bound = p_sig.bind(*args, **kwargs)
                    bound.apply_defaults()
                    if "dataset_id" in bound.arguments and get_current_tenant().edition == "cloud" and callable(orig_detail_fn):
                        _dtok = _DEPTH.set(1)
                        try:
                            _cur = await orig_detail_fn(bound.arguments["dataset_id"])
                        finally:
                            _DEPTH.reset(_dtok)
                        if not isinstance(_cur, dict) or not _clean_item(_cur)[1]:
                            raise TenantAccessDeniedError("Access denied: dataset not found in your workspace.")
                    raw_slug = bound.arguments.get("slug")
                    if not raw_slug and "dataset_id" not in bound.arguments and get_current_tenant().edition == "cloud":
                        base = (
                            bound.arguments.get("display_name")
                            or bound.arguments.get("filename")
                            or "dataset"
                        )
                        raw_slug = _cre.sub(r"[^a-z0-9_]+", "_", str(base).rsplit(".", 1)[0].lower()).strip("_") or "dataset"
                    if isinstance(raw_slug, str) and raw_slug.strip():
                        bound.arguments["slug"] = encode_tenant_slug(raw_slug.strip())
                    tok = _DEPTH.set(1)
                    try:
                        res = await orig_fn(*bound.args, **bound.kwargs)
                    finally:
                        _DEPTH.reset(tok)
                    if isinstance(res, dict):
                        cleaned, ok = _clean_item(res)
                        if not ok:
                            return None
                        return cleaned
                    return res
                return _with_slug
            g[fname] = _wrap_slug_fn(fn, sig)

        elif "dataset_id" in params:
            def _wrap_by_id(orig_fn, p_sig):
                @functools.wraps(orig_fn)
                async def _by_id(*args, **kwargs):
                    if _DEPTH.get() > 0:
                        return await orig_fn(*args, **kwargs)
                    bound = p_sig.bind(*args, **kwargs)
                    ds_id = bound.arguments.get("dataset_id")
                    tok = _DEPTH.set(1)
                    try:
                        if get_current_tenant().edition == "cloud" and ds_id and callable(orig_detail_fn):
                            raw_det = await orig_detail_fn(ds_id)
                            if isinstance(raw_det, dict) and "slug" in raw_det:
                                _, ok = _clean_item(raw_det)
                                if not ok:
                                    raise TenantAccessDeniedError("Cross-tenant access denied: dataset belongs to another user.")
                        res = await orig_fn(*args, **kwargs)
                    finally:
                        _DEPTH.reset(tok)
                    if isinstance(res, dict) and "slug" in res:
                        cleaned, ok = _clean_item(res)
                        if not ok:
                            raise TenantAccessDeniedError("Cross-tenant access denied: dataset belongs to another user.")
                        return cleaned
                    return res
                return _by_id
            g[fname] = _wrap_by_id(fn, sig)

    g["_CATALOG_TENANCY_WRAPPED"] = True


_install_catalog_tenancy_wrappers()
