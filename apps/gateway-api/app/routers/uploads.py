from __future__ import annotations

from pathlib import Path
import uuid

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from app.concierge.tools import DatasetProfile, profile_tabular_artifact
from rampage_contracts import ArtifactStore

router = APIRouter(prefix="/v1/uploads", tags=["uploads"])


class PresignRequest(BaseModel):
    filename: str
    content_type: str = "text/csv"


class PresignResponse(BaseModel):
    upload_url: str
    artifact_uri: str
    object_key: str


class DirectUploadResponse(BaseModel):
    artifact_uri: str
    filename: str
    profile: DatasetProfile | None = None


@router.post("/presign", response_model=PresignResponse)
def create_presigned_upload(req: PresignRequest) -> PresignResponse:
    store = ArtifactStore()
    store.ensure_bucket()
    safe_name = Path(req.filename).name
    key = f"uploads/{uuid.uuid4().hex[:12]}_{safe_name}"
    url, uri = store.presign_upload(key, content_type=req.content_type)
    return PresignResponse(upload_url=url, artifact_uri=uri, object_key=key)


@router.post("/direct", response_model=DirectUploadResponse)
async def upload_file_direct(file: UploadFile = File(...)) -> DirectUploadResponse:
    store = ArtifactStore()
    store.ensure_bucket()
    safe_name = Path(file.filename or "dataset.csv").name
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    key = f"uploads/{uuid.uuid4().hex[:12]}_{safe_name}"
    uri = store.upload_bytes(
        raw,
        key,
        content_type=file.content_type or "application/octet-stream",
    )
    profile = None
    if safe_name.lower().endswith((".csv", ".parquet")):
        profile = profile_tabular_artifact(store, uri)
    return DirectUploadResponse(artifact_uri=uri, filename=safe_name, profile=profile)


@router.get("/profile", response_model=DatasetProfile)
def get_dataset_profile(uri: str) -> DatasetProfile:
    return profile_tabular_artifact(ArtifactStore(), uri)
