"""
UploadStore - metadata table for uploaded files (CV / resume).

Table (auto-created in the Supabase Postgres database at startup, like the
chat tables - SUPABASE_DB_URL via pg8000):
  uploaded_files(id, user_id, filename, storage_path UNIQUE, mime_type,
                 size_bytes, kind, created_at)

CRUD runs through the Supabase REST API (PostgREST), same as the jobs and
chat tables. `storage_path` is the key that lets the assistant (or the
download endpoint) resolve the file inside the Storage bucket later.
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

DDL = [
    """CREATE TABLE IF NOT EXISTS uploaded_files (
        id bigserial PRIMARY KEY,
        user_id text NOT NULL,
        filename text NOT NULL,
        storage_path text NOT NULL UNIQUE,
        mime_type text,
        size_bytes bigint,
        kind text NOT NULL DEFAULT 'resume',
        created_at timestamptz NOT NULL DEFAULT now()
    )""",
    "CREATE INDEX IF NOT EXISTS idx_uploaded_files_user ON uploaded_files (user_id)",
]

COLUMNS = "id,user_id,filename,storage_path,mime_type,size_bytes,kind,created_at"


class UploadStore:
    """Uploaded-file registry (Supabase-backed)."""

    def __init__(self, url: Optional[str] = None, api_key: Optional[str] = None,
                 db_url: Optional[str] = None, user_id: Optional[str] = None):
        self.url = (url or os.getenv("SUPABASE_URL") or "").rstrip("/")
        self.api_key = api_key or os.getenv("SUPABASE_PUBLISHABLE_KEY") or ""
        self.db_url = db_url or os.getenv("SUPABASE_DB_URL") or ""
        self.default_user_id = user_id or os.getenv("CHAT_USER_ID", "local-user")
        self.tables_ready = False

    # ------------------------------------------------------------------
    # Table creation (direct Postgres, one-time per database)
    # ------------------------------------------------------------------
    def ensure_tables(self) -> bool:
        """Create the uploaded_files table. Tries the pooler URL, then 5432."""
        if not self.db_url:
            logger.warning("UploadStore: SUPABASE_DB_URL missing - table not created.")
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
                logger.info("UploadStore: uploaded_files table ready (attempt %s).",
                            attempt + 1)
                return True
            except Exception as e:
                logger.warning("UploadStore: DDL attempt %s failed: %s", attempt + 1, e)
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
              body: Optional[Any] = None, extra_headers: Optional[Dict[str, str]] = None):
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
    def add_file(self, filename: str, storage_path: str, mime_type: Optional[str],
                 size_bytes: int, kind: str = "resume",
                 user_id: Optional[str] = None) -> Dict[str, Any]:
        """Register one uploaded file; returns the inserted row (with id)."""
        uid = user_id or self.default_user_id
        row = {
            "user_id": uid,
            "filename": str(filename)[:200],
            "storage_path": storage_path,
            "mime_type": mime_type,
            "size_bytes": int(size_bytes or 0),
            "kind": kind or "resume",
        }
        response = self._rest("POST", "uploaded_files", body=row,
                              extra_headers={"Prefer": "return=representation"})
        rows = response.json()
        logger.info("UploadStore: registered '%s' (%s byte(s)).", filename, size_bytes)
        return rows[0] if rows else row

    def list_files(self, user_id: Optional[str] = None,
                   limit: int = 100) -> List[Dict[str, Any]]:
        """The user's uploaded files, newest first."""
        uid = user_id or self.default_user_id
        response = self._rest("GET", "uploaded_files", params={
            "select": COLUMNS,
            "user_id": f"eq.{uid}",
            "order": "created_at.desc",
            "limit": limit,
        })
        return response.json()

    def get_file(self, file_id, user_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        uid = user_id or self.default_user_id
        response = self._rest("GET", "uploaded_files", params={
            "select": COLUMNS, "id": f"eq.{file_id}",
            "user_id": f"eq.{uid}", "limit": 1,
        })
        rows = response.json()
        return rows[0] if rows else None

    def delete_file(self, file_id, user_id: Optional[str] = None) -> None:
        uid = user_id or self.default_user_id
        self._rest("DELETE", "uploaded_files", params={
            "id": f"eq.{file_id}", "user_id": f"eq.{uid}",
        })

