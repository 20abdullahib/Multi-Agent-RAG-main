"""
Uploads API - /v1/uploads (CV / resume files).

Endpoints:
  POST   /v1/uploads                 multipart upload (file + optional kind)
  GET    /v1/uploads                 list the user's uploaded files
  GET    /v1/uploads/{id}/download   proxy-download one file
  DELETE /v1/uploads/{id}            delete one file (storage object + row)

Validation comes from the environment:
  UPLOAD_ALLOWED_EXTENSIONS=pdf,docx,doc   (accepted file types)
  UPLOAD_MAX_SIZE_MB=15                    (max file size)

Everything lives in src/uploads/ : storage.py (Supabase Storage bucket),
store.py (uploaded_files table), router.py (this file).
"""

import asyncio
import logging
import os

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from fastapi.responses import Response

from src.uploads.storage import MIME_BY_EXT, UploadStorage

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/uploads", tags=["Uploads"])

_upload_store = None
_upload_storage = None


def set_upload_store(store) -> None:
    """Inject the UploadStore (called once at startup)."""
    global _upload_store
    _upload_store = store


def set_upload_storage(storage) -> None:
    """Inject the UploadStorage client (called once at startup)."""
    global _upload_storage
    _upload_storage = storage


def _require_ready():
    if _upload_store is None or _upload_storage is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Uploads are not initialized (check SUPABASE_* and UPLOAD_* settings).",
        )
    return _upload_store, _upload_storage


def _allowed_extensions():
    raw = os.getenv("UPLOAD_ALLOWED_EXTENSIONS", "pdf,docx,doc")
    return {e.strip().lstrip(".").lower() for e in raw.split(",") if e.strip()}


def _max_bytes() -> int:
    try:
        mb = float(os.getenv("UPLOAD_MAX_SIZE_MB", "15"))
    except (TypeError, ValueError):
        mb = 15.0
    return int(max(0.1, mb) * 1024 * 1024)


@router.post("", summary="Upload a CV / resume file (type + size validated from .env)")
async def upload_file(file: UploadFile = File(...), kind: str = Form("resume")):
    """
    Upload one file:

    - extension must be in UPLOAD_ALLOWED_EXTENSIONS (default pdf, docx, doc)
    - size must be <= UPLOAD_MAX_SIZE_MB (default 15 MB)
    - bytes go to the Supabase Storage bucket, metadata to uploaded_files
    """
    store, storage = _require_ready()

    filename = os.path.basename(file.filename or "file")
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    allowed = _allowed_extensions()
    if ext not in allowed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(f"File type '.{ext or '?'}' is not allowed. "
                    f"Accepted: {', '.join(sorted(allowed))}."),
        )

    # Bounded read: never buffer more than max + 1 bytes.
    max_bytes = _max_bytes()
    chunks, remaining = [], max_bytes + 1
    while remaining > 0:
        chunk = await file.read(min(1024 * 1024, remaining))
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    data = b"".join(chunks)
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(f"File is too large ({len(data) / (1024 * 1024):.1f} MB). "
                    f"Max size: {os.getenv('UPLOAD_MAX_SIZE_MB', '15')} MB."),
        )
    if not data:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail="Empty file.")

    mime = file.content_type or MIME_BY_EXT.get(ext, "application/octet-stream")
    try:
        stored = await asyncio.to_thread(
            storage.upload_file, filename, data, mime, store.default_user_id)
        row = await asyncio.to_thread(
            store.add_file, filename, stored["storage_path"], mime,
            len(data), kind)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Upload failed")
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY,
                            detail=f"Upload failed: {e}")
    row["public_url"] = storage.public_url(stored["storage_path"])
    return row


@router.get("", summary="List uploaded files (newest first, with public URLs)")
async def list_uploads():
    store, storage = _require_ready()
    try:
        rows = await asyncio.to_thread(store.list_files)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY,
                            detail=f"Failed to list uploads: {e}")
    for row in rows:
        row["public_url"] = storage.public_url(row.get("storage_path", ""))
    return rows


@router.get("/{file_id}/download", summary="Download one uploaded file")
async def download_upload(file_id: str):
    store, storage = _require_ready()
    try:
        row = await asyncio.to_thread(store.get_file, file_id)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY,
                            detail=f"Failed to load upload metadata: {e}")
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail="File not found.")
    try:
        data = await asyncio.to_thread(storage.download, row["storage_path"])
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY,
                            detail=f"Failed to fetch file from storage: {e}")
    safe_name = UploadStorage.safe_filename(row.get("filename") or "file")
    return Response(
        content=data,
        media_type=row.get("mime_type") or "application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
    )


@router.delete("/{file_id}", summary="Delete an uploaded file (storage object + row)")
async def delete_upload(file_id: str):
    store, storage = _require_ready()
    try:
        row = await asyncio.to_thread(store.get_file, file_id)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY,
                            detail=f"Failed to load upload metadata: {e}")
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail="File not found.")
    await asyncio.to_thread(storage.delete_object, row["storage_path"])
    await asyncio.to_thread(store.delete_file, file_id)
    return {"deleted": file_id}

