"""
ExtractionStore - parsed file contents for the tools layer (Supabase).

Every file the assistant processes through a tool (first: ATS resume
extraction) lands here, keyed by the uploaded_files.id:

  file_extractions(id, file_id UNIQUE, user_id, filename, kind, text_chars,
                   text_excerpt, structured jsonb, summary, ocr_used, model,
                   created_at, updated_at)

DDL runs over the direct Postgres connection (SUPABASE_DB_URL, pg8000) at
startup - same pattern as uploaded_files and the chat tables. CRUD goes
through the Supabase REST API (PostgREST) with merge-duplicates upserts.
"""

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import requests

logger = logging.getLogger(__name__)

DDL = [
    """CREATE TABLE IF NOT EXISTS file_extractions (
        id bigserial PRIMARY KEY,
        file_id bigint NOT NULL UNIQUE,
        user_id text NOT NULL,
        filename text,
        kind text NOT NULL DEFAULT 'resume',
        text_chars integer,
        text_excerpt text,
        structured jsonb,
        summary text,
        ocr_used boolean NOT NULL DEFAULT false,
        model text,
        created_at timestamptz NOT NULL DEFAULT now(),
        updated_at timestamptz NOT NULL DEFAULT now()
    )""",
    """CREATE INDEX IF NOT EXISTS idx_file_extractions_user
        ON file_extractions (user_id)""",
]

COLUMNS = ("id,file_id,user_id,filename,kind,text_chars,text_excerpt,"
           "structured,summary,ocr_used,model,created_at,updated_at")

class ExtractionStore:
    """Supabase-backed store for tool extractions of uploaded files."""

    def __init__(self, url: Optional[str] = None, api_key: Optional[str] = None,
                 db_url: Optional[str] = None, user_id: Optional[str] = None):
        self.url = (url or os.getenv("SUPABASE_URL") or "").rstrip("/")
        self.api_key = api_key or os.getenv("SUPABASE_PUBLISHABLE_KEY") or ""
        self.db_url = db_url or os.getenv("SUPABASE_DB_URL") or ""
        self.default_user_id = user_id or os.getenv("CHAT_USER_ID", "local-user")
        self.tables_ready = False

    # ------------------------------------------------------------------
    # Table creation (direct Postgres)
    # ------------------------------------------------------------------
    def ensure_table(self) -> bool:
        if not self.db_url:
            logger.warning("ExtractionStore: SUPABASE_DB_URL missing - "
                           "file_extractions table not created.")
            return False
        import pg8000
        from src.memory.chat_store import _conn_kwargs

        candidates = [self.db_url]
        if ":6543" in self.db_url:
            candidates.append(self.db_url.replace(":6543", ":5432"))
        for attempt, db_url in enumerate(candidates):
            try:
                conn = pg8000.connect(**_conn_kwargs(db_url))
                try:
                    for ddl in DDL:
                        conn.run(ddl)
                    conn.commit()
                finally:
                    conn.close()
                self.tables_ready = True
                logger.info("ExtractionStore: file_extractions table ready "
                            "(attempt %s).", attempt + 1)
                return True
            except Exception as e:
                logger.warning("ExtractionStore: DDL attempt %s failed: %s",
                               attempt + 1, e)
        return False

    # ------------------------------------------------------------------
    # REST helpers
    # ------------------------------------------------------------------
    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        headers = {
            "apikey": self.api_key,
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Connection": "close",
        }
        if extra:
            headers.update(extra)
        return headers

    def _rest(self, method: str, path: str, *, params: Optional[Dict] = None,
              body: Optional[Any] = None,
              extra_headers: Optional[Dict[str, str]] = None):
        response = requests.request(
            method,
            f"{self.url}/rest/v1/{path}",
            headers=self._headers(extra_headers),
            params=params,
            data=json.dumps(body) if body is not None else None,
            timeout=30,
        )
        response.raise_for_status()
        return response

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------
    def upsert(self, file_id: int, user_id: str, kind: str, filename: str,
               text_chars: int, text_excerpt: str,
               structured: Optional[Dict[str, Any]], summary: str,
               ocr_used: bool, model: Optional[str]) -> Optional[Dict[str, Any]]:
        """Insert or update the extraction row for one uploaded file."""
        now = datetime.now(timezone.utc).isoformat()
        row = {
            "file_id": int(file_id),
            "user_id": user_id or self.default_user_id,
            "filename": (filename or "")[:200],
            "kind": kind or "resume",
            "text_chars": int(text_chars or 0),
            "text_excerpt": (text_excerpt or "")[:4000],
            "structured": structured or {},
            "summary": (summary or "")[:2000],
            "ocr_used": bool(ocr_used),
            "model": model,
            "updated_at": now,
        }
        try:
            response = self._rest(
                "POST", "file_extractions",
                params={"on_conflict": "file_id"},
                body=row,
                extra_headers={"Prefer": "resolution=merge-duplicates,"
                                         "return=representation"},
            )
            rows = response.json()
            return rows[0] if rows else row
        except Exception as e:
            logger.warning("ExtractionStore: upsert failed for file %s: %s",
                           file_id, e)
            return None

    def get(self, file_id, user_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        uid = user_id or self.default_user_id
        try:
            response = self._rest("GET", "file_extractions", params={
                "select": COLUMNS, "file_id": f"eq.{file_id}",
                "user_id": f"eq.{uid}", "limit": 1,
            })
            rows = response.json()
            return rows[0] if rows else None
        except Exception as e:
            logger.warning("ExtractionStore: get failed for file %s: %s",
                           file_id, e)
            return None

    def latest_resume(self, user_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Most recently UPDATED extracted resume profile for the user.

        Ordered by updated_at (not created_at) so a re-extracted file wins
        over older rows even when its original insert predates them.
        """
        uid = user_id or self.default_user_id
        try:
            response = self._rest("GET", "file_extractions", params={
                "select": COLUMNS, "user_id": f"eq.{uid}",
                "kind": "eq.resume", "order": "updated_at.desc", "limit": 1,
            })
            rows = response.json()
            return rows[0] if rows else None
        except Exception as e:
            logger.warning("ExtractionStore: latest_resume failed: %s", e)
            return None