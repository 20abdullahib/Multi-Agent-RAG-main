"""
REST endpoints for the ATS tool (mounted at /v1/tools/ats in main.py):

  POST /v1/tools/ats/extract/{file_id}   extract a stored upload now
  GET  /v1/tools/ats/profile/{file_id}   fetch the stored extraction
  POST /v1/tools/ats/score               score a stored resume against a JD

The chat flow (/v1/chat/message) auto-invokes extraction when a file is
attached - these endpoints exist for direct API use and live testing.
"""

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel

from src.tools.ats.resume_parser import UnsupportedFileError
from src.tools.ats.store import ExtractionStore

from src.tools.ats.ats_scorer import parse_job_description, score_resume

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/tools/ats", tags=["tools-ats"])


class ExtractRequest(BaseModel):
    force: bool = False


class ScoreRequest(BaseModel):
    job_description: str
    file_id: Optional[int] = None


def _upload_store():
    """Uploads registry shared with src/api/routes (None when disabled)."""
    from src.api.routes import get_upload_store
    return get_upload_store()


def _store() -> ExtractionStore:
    return ExtractionStore()


@router.post("/extract/{file_id}",
             summary="Extract the contents of an uploaded file (ATS tool)")
async def extract_endpoint(file_id: int, payload: Optional[ExtractRequest] = None):
    store = _upload_store()
    if store is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="Uploads are not initialized on the server.")
    attached = store.get_file(file_id)
    if not attached:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail="File not found in uploads.")
    force = bool(payload.force) if payload else False
    try:
        from src.tools.ats.ats_tool import extract_attachment
        result = extract_attachment(attached, force=force)
    except UnsupportedFileError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        logger.warning("ATS extract endpoint failed for file %s: %s", file_id, e)
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY,
                            detail=f"Extraction failed: {e}")
    return {"file_id": file_id, "extraction": result}


@router.get("/profile/{file_id}",
            summary="Fetch the stored extraction for an uploaded file")
async def profile_endpoint(file_id: int):
    row = _store().get(file_id)
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail="No extraction stored for this file yet - "
                                   "POST /v1/tools/ats/extract/{file_id} first.")
    return row


@router.post("/score",
             summary="Score the latest extracted resume against a job description")
async def score_endpoint(payload: ScoreRequest):
    jd_text = (payload.job_description or "").strip()
    if len(jd_text) < 40:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail="job_description is too short - paste the "
                                   "full job description text.")
    store = _upload_store()
    user_id = (store.default_user_id if store else None)
    extraction = (_store().get(payload.file_id) if payload.file_id
                  else _store().latest_resume(user_id))
    if not extraction or not extraction.get("structured"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail="No extracted resume profile found - attach "
                                   "a CV in chat or POST /v1/tools/ats/extract "
                                   "first.")
    report = score_resume(extraction["structured"],
                          parse_job_description(jd_text))
    return {"file_id": extraction.get("file_id"),
            "filename": extraction.get("filename"),
            "report": report}

