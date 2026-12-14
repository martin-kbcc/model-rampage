from __future__ import annotations
from fastapi import HTTPException as _RawHTTPException, Request as _RawRequest
from fastapi.responses import Response as _RawResponse

import io
import mimetypes
from typing import Any

from fastapi import APIRouter, Response
import polars as pl

from rampage_contracts import ArtifactStore

router = APIRouter(prefix="/v1/artifacts", tags=["artifacts"])


@router.get("/canvas")
def fetch_canvas_payload(uri: str) -> dict[str, Any]:
    store = ArtifactStore()
    return store.get_json(uri)


@router.get("/raw")
def fetch_raw_artifact(uri: str, request: _RawRequest) -> _RawResponse:
    import mimetypes as _mimetypes

    if not isinstance(uri, str) or not uri.startswith("s3://"):
        raise _RawHTTPException(status_code=400, detail="Only s3:// artifact URIs are permitted.")

    clean_path = uri.split("?", 1)[0].lower()
    mime_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
        ".gif": "image/gif",
        ".pdf": "application/pdf",
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".flac": "audio/flac",
        ".ogg": "audio/ogg",
        ".m4a": "audio/mp4",
        ".mp4": "video/mp4",
        ".webm": "video/webm",
        ".mov": "video/quicktime",
        ".avi": "video/x-msvideo",
        ".mkv": "video/x-matroska",
    }
    ext = "." + clean_path.rsplit(".", 1)[-1] if "." in clean_path else ""
    media_type = mime_map.get(ext) or _mimetypes.guess_type(clean_path)[0] or "application/octet-stream"

    store = ArtifactStore()
    try:
        data = store.download_bytes(uri)
    except Exception as exc:
        raise _RawHTTPException(status_code=404, detail=f"Artifact not found: {exc}")

    total = len(data)
    range_hdr = request.headers.get("range")
    if range_hdr and range_hdr.startswith("bytes=") and total > 0:
        try:
            start_s, end_s = range_hdr[6:].split("-", 1)
            start = int(start_s) if start_s else 0
            end = int(end_s) if end_s else total - 1
            start = max(0, min(start, total - 1))
            end = max(start, min(end, total - 1))
            chunk = data[start : end + 1]
            return _RawResponse(
                content=chunk,
                status_code=206,
                media_type=media_type,
                headers={
                    "Accept-Ranges": "bytes",
                    "Content-Range": f"bytes {start}-{end}/{total}",
                    "Content-Length": str(len(chunk)),
                },
            )
        except Exception:
            pass

    return _RawResponse(
        content=data,
        media_type=media_type,
        headers={"Accept-Ranges": "bytes", "Content-Length": str(total)},
    )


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
