from __future__ import annotations

import io
from typing import Any

from fastapi import APIRouter, Response
import polars as pl

from rampage_contracts import ArtifactStore

router = APIRouter(prefix="/v1/artifacts", tags=["artifacts"])


@router.get("/canvas")
def fetch_canvas_payload(uri: str) -> dict[str, Any]:
    store = ArtifactStore()
    return store.get_json(uri)


@router.get("/download-url")
def create_download_url(uri: str) -> dict[str, str]:
    store = ArtifactStore()
    return {"artifact_uri": uri, "download_url": store.presign_download(uri)}


@router.get("/download-csv")
def export_parquet_as_csv(uri: str) -> Response:
    """Converts specialist Parquet outputs on-the-fly to CSV via Polars so business users can open results in Excel."""
    store = ArtifactStore()
    raw = store.download_bytes(uri)
    df = pl.read_parquet(io.BytesIO(raw)) if uri.lower().endswith(".parquet") else pl.read_csv(io.BytesIO(raw))
    csv_bytes = df.write_csv().encode("utf-8")
    filename = uri.rsplit("/", 1)[-1].replace(".parquet", ".csv")
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
