"""
ToolRegistry - Supabase-backed catalog of assistant tools.

The `tools_registry` table holds the FULL documentation of every tool so the
LLM agent (and humans via GET /v1/tools) always knows:
  - what the tool does (description)
  - when to route to it (use_when)
  - how to use it (instructions)
  - which parameters it accepts (parameters, JSONB)
  - example prompts (examples, JSONB)

Table (auto-created at startup, SUPABASE_DB_URL via pg8000, same pattern as
uploaded_files / chat tables):

  tools_registry(id, name UNIQUE, title, folder, description, instructions,
                 parameters jsonb, examples jsonb, version, enabled,
                 created_at, updated_at)

Rows are upserted through the Supabase REST API (PostgREST). If the table is
unreachable, the built-in DEFAULT_TOOLS docs are used in memory so the
assistant keeps working offline.
"""

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Built-in tool definitions (seeded into tools_registry, one row per tool)
# ---------------------------------------------------------------------------
DEFAULT_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "ats",
        "title": "ATS Resume Analyzer",
        "folder": "src/tools/ats",
        "description": (
            "Applicant-Tracking-System style resume analysis. Extracts the candidate "
            "profile (name, contact, skills, experience, education, languages) from an "
            "attached CV/resume file - PDF, DOCX, TXT or image, with NVIDIA vision OCR "
            "for scanned PDFs and photos - and stores it. Can also score the extracted "
            "resume against a pasted job description with transparent recruiter-style "
            "rules (must-have/nice-to-have skills match, experience and degree "
            "knockouts) and return a Shortlist / Review / Reject decision with gaps "
            "and improvement tips."
        ),
        "use_when": (
            "the user attaches a CV/resume file in chat and wants its information "
            "extracted, asks to parse/analyze a resume, or asks to match/score/check "
            "a CV against a job description (ATS score)"
        ),
        "instructions": (
            "Two modes, chosen automatically. "
            "(1) EXTRACT - runs by itself when a chat message carries an attachment; "
            "no parameters needed: the chat layer passes the attachment record and the "
            "tool downloads the file from Supabase Storage, pulls out the text (text "
            "layer first, OCR fallback for scans) and stores the structured profile in "
            "the file_extractions table. Non-resume documents are summarized instead. "
            "(2) SCORE - include the FULL job description text in the optimized prompt; "
            "the tool scores the most recently extracted resume against it. Only one "
            "resume profile per user exists for now - the latest extraction is used. "
            "If the user asks for a score without ever attaching a CV, the answer "
            "politely asks them to attach it first."
        ),
        "parameters": [
            {
                "name": "attachment",
                "type": "object",
                "required": False,
                "description": "Chat attachment record {id, filename, storage_path, "
                               "mime_type, kind, ...}; provided automatically by the "
                               "chat layer - never invent it.",
            },
            {
                "name": "job_description",
                "type": "string",
                "required": False,
                "description": "Full job-description text pasted in the message; "
                               "enables SCORE mode.",
            },
            {
                "name": "mode",
                "type": "extract | score",
                "required": False,
                "description": "Auto-detected: attachment present -> extract; job "
                               "description + existing profile -> score; both -> "
                               "extract then score.",
            },
        ],
        "examples": [
            "\"Here is my CV\" + attached resume.pdf -> extraction + stored profile",
            "\"Score my resume against this job: <full JD text>\" -> ATS decision",
            "\"Extract my information from the attached CV\" -> structured profile",
        ],
        "version": "1.0.0",
        "enabled": True,
    },
]

DDL = [
    """CREATE TABLE IF NOT EXISTS tools_registry (
        id bigserial PRIMARY KEY,
        name text NOT NULL UNIQUE,
        title text NOT NULL DEFAULT '',
        folder text NOT NULL DEFAULT '',
        description text NOT NULL DEFAULT '',
        instructions text NOT NULL DEFAULT '',
        parameters jsonb NOT NULL DEFAULT '[]'::jsonb,
        examples jsonb NOT NULL DEFAULT '[]'::jsonb,
        version text NOT NULL DEFAULT '1.0.0',
        enabled boolean NOT NULL DEFAULT true,
        created_at timestamptz NOT NULL DEFAULT now(),
        updated_at timestamptz NOT NULL DEFAULT now()
    )""",
]

COLUMNS = ("name,title,folder,description,instructions,parameters,examples,"
           "version,enabled")

class ToolRegistry:
    """Supabase-backed tool catalog with an in-code fallback."""

    def __init__(self, url: Optional[str] = None, api_key: Optional[str] = None,
                 db_url: Optional[str] = None):
        self.url = (url or os.getenv("SUPABASE_URL") or "").rstrip("/")
        self.api_key = api_key or os.getenv("SUPABASE_PUBLISHABLE_KEY") or ""
        self.db_url = db_url or os.getenv("SUPABASE_DB_URL") or ""
        self.tables_ready = False

    # ------------------------------------------------------------------
    # Table creation (direct Postgres, one-time per database)
    # ------------------------------------------------------------------
    def ensure_table(self) -> bool:
        """Create tools_registry. Tries the pooler URL, then 5432."""
        if not self.db_url:
            logger.warning("ToolRegistry: SUPABASE_DB_URL missing - table not created.")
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
                logger.info("ToolRegistry: tools_registry table ready (attempt %s).",
                            attempt + 1)
                return True
            except Exception as e:
                logger.warning("ToolRegistry: DDL attempt %s failed: %s",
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
    # Seed + read
    # ------------------------------------------------------------------
    def seed_defaults(self) -> bool:
        """Upsert the built-in tool docs (idempotent, keyed by name)."""
        now = datetime.now(timezone.utc).isoformat()
        rows = []
        for tool in DEFAULT_TOOLS:
            row = {k: tool.get(k) for k in COLUMNS.split(",") if k in tool}
            row["updated_at"] = now
            rows.append(row)
        try:
            self._rest(
                "POST", "tools_registry",
                params={"on_conflict": "name"},
                body=rows,
                extra_headers={"Prefer": "resolution=merge-duplicates,"
                                         "return=representation"},
            )
            logger.info("ToolRegistry: seeded %s built-in tool doc(s).", len(rows))
            return True
        except Exception as e:
            logger.warning("ToolRegistry: seeding failed: %s", e)
            return False

    def list_tools(self, enabled_only: bool = False) -> List[Dict[str, Any]]:
        """All tool docs; falls back to DEFAULT_TOOLS when Supabase is down."""
        try:
            params: Dict[str, Any] = {"select": COLUMNS, "order": "name.asc"}
            if enabled_only:
                params["enabled"] = "eq.true"
            return self._rest("GET", "tools_registry", params=params).json()
        except Exception as e:
            logger.warning("ToolRegistry: listing tools failed (%s) - "
                           "using built-in docs.", e)
            tools = [dict(t) for t in DEFAULT_TOOLS]
            return ([t for t in tools if t.get("enabled", True)]
                    if enabled_only else tools)

    def iter_tools(self, enabled_only: bool = True) -> List[Dict[str, Any]]:
        return self.list_tools(enabled_only=enabled_only)

    def get_tool(self, name: str) -> Optional[Dict[str, Any]]:
        for tool in self.list_tools():
            if tool.get("name") == name:
                return tool
        return None

    # ------------------------------------------------------------------
    # Prompt building for the Router Agent
    # ------------------------------------------------------------------
    @staticmethod
    def _format_parameters(parameters: Any) -> str:
        if not parameters:
            return "none"
        try:
            parts = []
            for p in parameters:
                req = "required" if p.get("required") else "optional"
                parts.append(f"{p.get('name')} ({p.get('type')}, {req}): "
                             f"{p.get('description', '')}")
            return "; ".join(parts)
        except Exception:
            return "none"

    def tools_prompt_text(self) -> str:
        """
        Compact one-block-per-tool listing for the router system prompt:
        name: title - purpose. Use when: triggers. Params: ...
        """
        blocks = []
        for tool in self.iter_tools(enabled_only=True):
            blocks.append(
                f"{tool.get('name')}: {tool.get('title')} - "
                f"{tool.get('description', '')} "
                f"Use when: {tool.get('use_when', '')}. "
                f"Params: {self._format_parameters(tool.get('parameters'))}"
            )
        return "\n".join(blocks) if blocks else "(none registered yet)"