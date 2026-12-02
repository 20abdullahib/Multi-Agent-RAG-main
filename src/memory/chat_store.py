"""
ChatStore - persistent chat sessions, messages, and long-term user memory.

Storage (Supabase):
  - Tables are auto-created in the Supabase Postgres database at startup
    (SUPABASE_DB_URL, via pg8000). RLS is left OFF for the local single-user
    setup - add policies when auth arrives.
  - CRUD runs through the Supabase REST API (PostgREST), like the jobs table.

Tables:
  chat_sessions(id, user_id, title, created_at, updated_at)
  chat_messages(id, session_id, user_id, role, content, created_at)
  user_memory(id, user_id, fact_key, fact_value, updated_at)  UNIQUE(user_id, fact_key)
"""

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)

DDL = [
    """CREATE TABLE IF NOT EXISTS chat_sessions (
        id text PRIMARY KEY,
        user_id text NOT NULL,
        title text NOT NULL DEFAULT 'New chat',
        created_at timestamptz NOT NULL DEFAULT now(),
        updated_at timestamptz NOT NULL DEFAULT now()
    )""",
    """CREATE TABLE IF NOT EXISTS chat_messages (
        id bigserial PRIMARY KEY,
        session_id text NOT NULL,
        user_id text NOT NULL,
        role text NOT NULL,
        content text NOT NULL,
        attachment text,
        created_at timestamptz NOT NULL DEFAULT now()
    )""",
    # Existing databases: add the attachment column (idempotent).
    "ALTER TABLE chat_messages ADD COLUMN IF NOT EXISTS attachment text",
    "CREATE INDEX IF NOT EXISTS idx_chat_messages_session ON chat_messages (session_id)",
    "CREATE INDEX IF NOT EXISTS idx_chat_sessions_user ON chat_sessions (user_id)",
    """CREATE TABLE IF NOT EXISTS user_memory (
        id bigserial PRIMARY KEY,
        user_id text NOT NULL,
        fact_key text NOT NULL,
        fact_value text NOT NULL,
        updated_at timestamptz NOT NULL DEFAULT now(),
        UNIQUE (user_id, fact_key)
    )""",
]


def _conn_kwargs(db_url: str) -> Dict[str, Any]:
    if "://" not in db_url:
        db_url = "postgresql://" + db_url
    u = urlparse(db_url)
    return {
        "user": u.username,
        "password": u.password,
        "host": u.hostname,
        "port": u.port or 5432,
        "database": (u.path or "/postgres").lstrip("/"),
        "timeout": 30,
    }


class ChatStore:
    """Persistent chat sessions + long-term user memory (Supabase-backed)."""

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
        """Create the chat tables. Tries the pooler URL, then direct 5432."""
        if not self.db_url:
            logger.warning("ChatStore: SUPABASE_DB_URL missing - tables not created.")
            return False
        import pg8000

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
                logger.info("ChatStore: chat tables ready (attempt %s).", attempt + 1)
                return True
            except Exception as e:
                logger.warning("ChatStore: DDL attempt %s failed: %s", attempt + 1, e)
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

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------
    def create_session(self, title: str = "New chat",
                       user_id: Optional[str] = None) -> Dict[str, Any]:
        uid = user_id or self.default_user_id
        session_id = uuid.uuid4().hex
        now = self._now_iso()
        self._rest("POST", "chat_sessions", body={
            "id": session_id, "user_id": uid, "title": title[:120],
            "created_at": now, "updated_at": now,
        })
        return {"session_id": session_id, "title": title[:120], "user_id": uid}

    def list_sessions(self, user_id: Optional[str] = None,
                      limit: int = 50) -> List[Dict[str, Any]]:
        uid = user_id or self.default_user_id
        response = self._rest("GET", "chat_sessions", params={
            "select": "id,title,created_at,updated_at",
            "user_id": f"eq.{uid}",
            "order": "updated_at.desc",
            "limit": limit,
        })
        return response.json()

    def rename_session(self, session_id: str, title: str,
                       user_id: Optional[str] = None) -> None:
        uid = user_id or self.default_user_id
        self._rest("PATCH", "chat_sessions", params={
            "id": f"eq.{session_id}", "user_id": f"eq.{uid}",
        }, body={"title": title[:120], "updated_at": self._now_iso()})

    def touch_session(self, session_id: str, user_id: Optional[str] = None) -> None:
        uid = user_id or self.default_user_id
        self._rest("PATCH", "chat_sessions", params={
            "id": f"eq.{session_id}", "user_id": f"eq.{uid}",
        }, body={"updated_at": self._now_iso()})

    def delete_session(self, session_id: str,
                       user_id: Optional[str] = None) -> None:
        uid = user_id or self.default_user_id
        self._rest("DELETE", "chat_messages", params={
            "session_id": f"eq.{session_id}", "user_id": f"eq.{uid}",
        })
        self._rest("DELETE", "chat_sessions", params={
            "id": f"eq.{session_id}", "user_id": f"eq.{uid}",
        })

    def session_title(self, session_id: str,
                      user_id: Optional[str] = None) -> str:
        uid = user_id or self.default_user_id
        response = self._rest("GET", "chat_sessions", params={
            "select": "title", "id": f"eq.{session_id}",
            "user_id": f"eq.{uid}", "limit": 1,
        })
        rows = response.json()
        return rows[0]["title"] if rows else "New chat"

    # ------------------------------------------------------------------
    # Messages
    # ------------------------------------------------------------------
    def add_message(self, session_id: str, role: str, content: str,
                    user_id: Optional[str] = None,
                    attachment: Optional[str] = None) -> Dict[str, Any]:
        uid = user_id or self.default_user_id
        body: Dict[str, Any] = {
            "session_id": session_id, "user_id": uid,
            "role": role, "content": content,
        }
        if attachment:
            # Friendly filename of an attached upload (path lives in uploaded_files).
            body["attachment"] = str(attachment)[:200]
        self._rest("POST", "chat_messages", body=body)
        self.touch_session(session_id, uid)
        # Auto-title from the first user message.
        if role == "user":
            try:
                if self.session_title(session_id, uid) == "New chat":
                    self.rename_session(session_id, content.strip()[:60], uid)
            except Exception as e:
                logger.warning("ChatStore: auto-title failed: %s", e)
        return {"session_id": session_id, "role": role, "content": content}

    def get_messages(self, session_id: str, user_id: Optional[str] = None,
                     limit: int = 200) -> List[Dict[str, Any]]:
        uid = user_id or self.default_user_id
        response = self._rest("GET", "chat_messages", params={
            "select": "role,content,attachment,created_at",
            "session_id": f"eq.{session_id}", "user_id": f"eq.{uid}",
            "order": "created_at.asc",
            "limit": limit,
        })
        return response.json()

    # ------------------------------------------------------------------
    # Long-term user memory (personal facts)
    # ------------------------------------------------------------------
    def get_user_facts(self, user_id: Optional[str] = None) -> Dict[str, str]:
        uid = user_id or self.default_user_id
        response = self._rest("GET", "user_memory", params={
            "select": "fact_key,fact_value", "user_id": f"eq.{uid}",
            "order": "updated_at.desc", "limit": 100,
        })
        return {row["fact_key"]: row["fact_value"] for row in response.json()}

    def get_user_facts_stamped(self, user_id: Optional[str] = None) -> Dict[str, str]:
        """Facts with their last-updated date appended (chat context form).

        Example: {"skills": "c#, python (from 2026-11-30)"} - lets the LLM
        prefer fresh facts over stale ones instead of guessing which is newer.
        """
        uid = user_id or self.default_user_id
        response = self._rest("GET", "user_memory", params={
            "select": "fact_key,fact_value,updated_at", "user_id": f"eq.{uid}",
            "order": "updated_at.desc", "limit": 100,
        })
        out: Dict[str, str] = {}
        for row in response.json():
            value = str(row.get("fact_value") or "")
            updated = str(row.get("updated_at") or "")[:10]
            out[row["fact_key"]] = (f"{value} (from {updated})"
                                    if value and updated else value)
        return out

    def upsert_facts(self, facts: Dict[str, str],
                     user_id: Optional[str] = None) -> int:
        """Merge facts into user_memory (upsert on user_id+fact_key)."""
        uid = user_id or self.default_user_id
        rows = [{"user_id": uid, "fact_key": str(k)[:60],
                 "fact_value": str(v)[:300], "updated_at": self._now_iso()}
                for k, v in facts.items() if str(k).strip() and str(v).strip()]
        if not rows:
            return 0
        self._rest("POST", "user_memory", body=rows,
                   params={"on_conflict": "user_id,fact_key"},
                   extra_headers={
                       "Prefer": "resolution=merge-duplicates,return=minimal",
                   })
        logger.info("ChatStore: upserted %s user fact(s).", len(rows))
        return len(rows)

    def delete_fact(self, fact_key: str, user_id: Optional[str] = None) -> None:
        uid = user_id or self.default_user_id
        self._rest("DELETE", "user_memory", params={
            "user_id": f"eq.{uid}", "fact_key": f"eq.{fact_key}",
        })
