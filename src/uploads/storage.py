"""
UploadStorage - Supabase Storage for uploaded files (CV / resume).

The bucket is created automatically at startup if it does not exist:
  - Bucket metadata lives in the `storage.buckets` table, so we create it
    through the direct Postgres connection (SUPABASE_DB_URL, via pg8000) -
    the publishable key alone cannot manage buckets.
  - Two RLS policies on storage.objects allow the publishable (anon) key
    to upload into and read from this bucket only.

File bytes are uploaded through the Storage REST API:
  POST {SUPABASE_URL}/storage/v1/object/{bucket}/{path}

Env vars:
  UPLOAD_BUCKET=uploads
  SUPABASE_URL / SUPABASE_PUBLISHABLE_KEY / SUPABASE_DB_URL (shared)
"""

import logging
import os
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from urllib.parse import quote

import requests

logger = logging.getLogger(__name__)

MIME_BY_EXT = {
    "pdf": "application/pdf",
    "doc": "application/msword",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


def _safe_bucket(name: str) -> str:
    """Bucket ids in Supabase are lowercase [a-z0-9_-]."""
    b = re.sub(r"[^a-z0-9_-]", "", (name or "uploads").lower())
    return b or "uploads"


class UploadStorage:
    """Supabase Storage wrapper: ensure bucket, upload, public URL, delete."""

    def __init__(self, url: Optional[str] = None, api_key: Optional[str] = None,
                 db_url: Optional[str] = None, bucket: Optional[str] = None):
        self.url = (url or os.getenv("SUPABASE_URL") or "").rstrip("/")
        self.api_key = api_key or os.getenv("SUPABASE_PUBLISHABLE_KEY") or ""
        self.db_url = db_url or os.getenv("SUPABASE_DB_URL") or ""
        self.bucket = _safe_bucket(bucket or os.getenv("UPLOAD_BUCKET", "uploads"))
        self.bucket_ready = False

    # ------------------------------------------------------------------
    # Bucket management (direct Postgres - the publishable key cannot
    # create buckets or policies, but the SQL connection can).
    # ------------------------------------------------------------------
    def _policy_ddl(self):
        """Idempotent RLS policies: anon may insert into / read this bucket."""
        b = self.bucket
        return [
            "DO $$ BEGIN "
            "IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE schemaname = 'storage' "
            "AND tablename = 'objects' AND policyname = 'allow anon upload to " + b + "') THEN "
            'CREATE POLICY "allow anon upload to ' + b + '" ON storage.objects '
            "FOR INSERT TO anon WITH CHECK (bucket_id = '" + b + "'); "
            "END IF; END $$;",
            "DO $$ BEGIN "
            "IF NOT EXISTS (SELECT 1 FROM pg_policies WHERE schemaname = 'storage' "
            "AND tablename = 'objects' AND policyname = 'allow anon read " + b + "') THEN "
            'CREATE POLICY "allow anon read ' + b + '" ON storage.objects '
            "FOR SELECT TO anon USING (bucket_id = '" + b + "'); "
            "END IF; END $$;",
        ]

    def ensure_bucket(self) -> bool:
        """Create the bucket + anon policies if missing (idempotent)."""
        if not self.db_url:
            logger.warning("UploadStorage: SUPABASE_DB_URL missing - bucket not ensured.")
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
                    conn.run(
                        'INSERT INTO storage.buckets (id, name, "public") '
                        f"VALUES ('{self.bucket}', '{self.bucket}', true) "
                        "ON CONFLICT (id) DO NOTHING"
                    )
                    for ddl in self._policy_ddl():
                        try:
                            conn.run(ddl)
                        except Exception as pe:
                            # "policy already exists" is fine - keep going.
                            logger.debug("UploadStorage: policy note: %s", pe)
                    conn.commit()
                finally:
                    conn.close()
                self.bucket_ready = True
                logger.info("UploadStorage: bucket '%s' ready (public read).", self.bucket)
                return True
            except Exception as e:
                logger.warning("UploadStorage: bucket attempt %s failed: %s",
                               attempt + 1, e)
        return False

    # ------------------------------------------------------------------
    # REST helpers
    # ------------------------------------------------------------------
    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        # Connection: close avoids dead pooled sockets on flaky networks.
        headers = {
            "apikey": self.api_key,
            "Authorization": f"Bearer {self.api_key}",
            "Connection": "close",
        }
        if extra:
            headers.update(extra)
        return headers

    @staticmethod
    def safe_filename(filename: str) -> str:
        """Display-safe filename (no separators/control chars), original look."""
        name = os.path.basename(str(filename or "file")).strip()
        name = re.sub(r"[^A-Za-z0-9 ._()-]", "_", name).strip("._ ") or "file"
        return name[:120]

    def object_path(self, filename: str, user_id: str) -> str:
        """Unique storage key: {user_id}/{timestamp}_{uuid8}_{safe_name}."""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        return f"{user_id}/{stamp}_{uuid.uuid4().hex[:8]}_{self.safe_filename(filename)}"

    def upload_file(self, filename: str, data: bytes, mime: str,
                    user_id: str) -> Dict[str, Any]:
        """Upload bytes to the bucket; returns {storage_path, public_url}."""
        path = self.object_path(filename, user_id)
        url = f"{self.url}/storage/v1/object/{self.bucket}/{quote(path)}"
        headers = self._headers({"Content-Type": mime or "application/octet-stream"})

        def _post():
            return requests.post(url, headers=headers, data=data, timeout=60)

        response = _post()
        if (response.status_code in (400, 404)
                and "Bucket not found" in response.text
                and not self.bucket_ready):
            # Bucket disappeared or was never created - create it once, retry.
            logger.warning("UploadStorage: bucket missing - creating '%s' and retrying.",
                           self.bucket)
            if self.ensure_bucket():
                response = _post()
        response.raise_for_status()
        return {"storage_path": path, "public_url": self.public_url(path)}

    def public_url(self, path: str) -> str:
        """Public read URL (bucket is public; see docs/uploads.md)."""
        return f"{self.url}/storage/v1/object/public/{self.bucket}/{quote(path)}"

    def delete_object(self, path: str) -> bool:
        try:
            url = f"{self.url}/storage/v1/object/{self.bucket}/{quote(path)}"
            response = requests.delete(url, headers=self._headers(), timeout=30)
            response.raise_for_status()
            return True
        except Exception as e:
            logger.warning("UploadStorage: delete failed for %s: %s", path, e)
            return False

    def download(self, path: str) -> bytes:
        """Fetch the file bytes (public bucket, so no signed URL needed)."""
        response = requests.get(self.public_url(path), headers=self._headers(),
                                timeout=60)
        response.raise_for_status()
        return response.content

