"""
Supabase REST client for the `jobs` table (market data source of truth).

Reads rows via PostgREST using the project URL + publishable key:
    GET {SUPABASE_URL}/rest/v1/jobs?select=...&order=created_at.desc

This client is READ-ONLY: the table is filled by the data collector
(Task 1); this module only fetches rows so the RAG layer can index and
answer from them. Row -> shared job format mapping happens here so every
other module can ignore storage details.
"""

import logging
import time
import os
import re
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

JOB_COLUMNS = (
    "job_id,source,title,description,skills,budget_usd,pay_type,"
    "client_country,posted_date,language,job_url,created_at"
)


class SupabaseJobsClient:
    """Read-only REST access to the Supabase `jobs` table."""

    def __init__(self, url: Optional[str] = None, api_key: Optional[str] = None, table: str = "jobs"):
        """
        Args:
            url: Supabase project URL. Falls back to SUPABASE_URL env var.
            api_key: Publishable (anon) key. Falls back to SUPABASE_PUBLISHABLE_KEY env var.
            table: Table name (default: "jobs").
        """
        self.url = (url or os.getenv("SUPABASE_URL") or "").rstrip("/")
        self.api_key = api_key or os.getenv("SUPABASE_PUBLISHABLE_KEY")
        if not self.url or not self.api_key:
            raise ValueError(
                "SupabaseJobsClient requires SUPABASE_URL and "
                "SUPABASE_PUBLISHABLE_KEY in the environment."
            )
        self.table = table

    def _headers(self) -> Dict[str, str]:
        # Connection: close avoids dead pooled sockets on flaky networks.
        return {
            "apikey": self.api_key,
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "Connection": "close",
        }

    def fetch_jobs(self, limit: Optional[int] = None, page_size: int = 500) -> List[Dict[str, Any]]:
        """
        Fetch job rows (newest first) with offset pagination.

        Args:
            limit: Optional maximum number of rows to fetch (None = all).
            page_size: Rows per request (PostgREST caps at 1000).

        Returns:
            List of shared-format job dicts:
            {job_id, source, title, description, skills, budget_usd,
             pay_type, client_country, posted_date, language, job_url}
        """
        rows: List[Dict[str, Any]] = []
        offset = 0
        first_page_attempts = 0
        while True:
            response = requests.get(
                f"{self.url}/rest/v1/{self.table}",
                headers=self._headers(),
                params={
                    "select": JOB_COLUMNS,
                    "order": "created_at.desc",
                    "limit": page_size,
                    "offset": offset,
                },
                timeout=30,
            )
            response.raise_for_status()
            batch = response.json()
            if not batch and offset == 0 and first_page_attempts < 2:
                # Rare transient glitch: the cloud REST proxy sometimes returns an
                # empty first page to long-lived processes - retry, then continue.
                first_page_attempts += 1
                logger.warning(
                    "SupabaseJobsClient: empty first page (attempt %s) - retrying...",
                    first_page_attempts,
                )
                time.sleep(2)
                continue
            rows.extend(batch)
            if len(batch) < page_size or (limit is not None and len(rows) >= limit):
                break
            offset += page_size
        if limit is not None:
            rows = rows[:limit]
        logger.info("SupabaseJobsClient: fetched %s job row(s).", len(rows))
        return [self._to_shared(row) for row in rows]

    @staticmethod
    def _to_shared(row: Dict[str, Any]) -> Dict[str, Any]:
        """Map a raw `jobs` row to the shared job format used across the project."""
        budget = row.get("budget_usd")
        try:
            budget = round(float(budget), 2) if budget is not None else None
        except (TypeError, ValueError):
            budget = None
        skills = row.get("skills") or []
        return {
            "job_id": row.get("job_id"),
            "source": row.get("source"),
            "title": row.get("title") or "",
            "description": row.get("description") or "",
            "skills": list(skills),
            "budget_usd": budget,
            "pay_type": row.get("pay_type"),
            "client_country": row.get("client_country"),
            "posted_date": str(row.get("posted_date")) if row.get("posted_date") else None,
            "language": row.get("language"),
            "job_url": row.get("job_url"),
        }

    def count_jobs(self) -> int:
        """Total row count via the Content-Range header (Prefer: count=exact)."""
        response = requests.get(
            f"{self.url}/rest/v1/{self.table}",
            headers={**self._headers(), "Prefer": "count=exact"},
            params={"select": "job_id", "limit": 1},
            timeout=30,
        )
        response.raise_for_status()
        content_range = response.headers.get("Content-Range", "")
        # e.g. "0-0/57"
        if "/" in content_range:
            try:
                return int(content_range.split("/")[-1])
            except ValueError:
                pass
        return len(response.json())

    def search_jobs(self, keywords: List[str], limit: int = 10) -> List[Dict[str, Any]]:
        """
        Keyword search over title/description via PostgREST ilike filters.

        Args:
            keywords: Cleaned search tokens (letters/digits, length >= 3).
            limit: Max rows to return.
        """
        if not keywords:
            return []
        ors = []
        for kw in keywords[:6]:
            safe = re.sub(r"[^A-Za-z0-9 ]", "", kw).strip()
            if len(safe) < 3:
                continue
            ors.append(f"title.ilike.*{safe}*")
            ors.append(f"description.ilike.*{safe}*")
        if not ors:
            return []
        response = requests.get(
            f"{self.url}/rest/v1/{self.table}",
            headers=self._headers(),
            params={
                "select": JOB_COLUMNS,
                "or": "(" + ",".join(ors) + ")",
                "order": "posted_date.desc",
                "limit": limit,
            },
            timeout=30,
        )
        response.raise_for_status()
        rows = response.json()
        logger.info("SupabaseJobsClient: keyword search %s -> %s row(s).", keywords[:4], len(rows))
        return [self._to_shared(row) for row in rows]

    def query_jobs(self, filters: Optional[Dict[str, Any]] = None,
                   limit: int = 10) -> List[Dict[str, Any]]:
        """
        Structured query built from router-extracted filters.

        Supported filter keys:
            source, language, budget_min, budget_max, posted_after, keywords

        Combined with PostgREST `and=(...)` (nested `or=(...)` for keywords);
        on a 400 the keyword block is dropped and the query retried without it.
        """
        filters = filters or {}
        params: Dict[str, Any] = {
            "select": JOB_COLUMNS,
            "order": "posted_date.desc",
            "limit": max(1, min(int(limit or 10), 100)),
        }
        conds: List[str] = []
        if filters.get("source"):
            conds.append(f"source=eq.{filters['source']}")
        if filters.get("language"):
            conds.append(f"language=eq.{filters['language']}")
        if filters.get("budget_min") is not None:
            conds.append(f"budget_usd=gte.{filters['budget_min']}")
        if filters.get("budget_max") is not None:
            conds.append(f"budget_usd=lte.{filters['budget_max']}")
        if filters.get("posted_after"):
            conds.append(f"posted_date=gte.{filters['posted_after']}")
        keyword_conds: List[str] = []
        for kw in (filters.get("keywords") or [])[:6]:
            safe = re.sub(r"[^A-Za-z0-9 ]", "", str(kw)).strip()
            if len(safe) < 3:
                continue
            keyword_conds.append(f"title.ilike.*{safe}*")
            keyword_conds.append(f"description.ilike.*{safe}*")
        if keyword_conds:
            conds.append("or=(" + ",".join(keyword_conds) + ")")

        if conds:
            params["and"] = "(" + ",".join(conds) + ")"

        def _run(query_params: Dict[str, Any]) -> requests.Response:
            return requests.get(
                f"{self.url}/rest/v1/{self.table}",
                headers=self._headers(),
                params=query_params,
                timeout=30,
            )

        response = _run(params)
        if response.status_code == 400 and keyword_conds:
            # Retry without the keyword block (some filter combos may be invalid).
            logger.warning("SupabaseJobsClient: query 400 - retrying without keywords.")
            retry_conds = [c for c in conds if not c.startswith("or=(")]
            params.pop("and", None)
            if retry_conds:
                params["and"] = "(" + ",".join(retry_conds) + ")"
            response = _run(params)
        response.raise_for_status()
        rows = response.json()
        logger.info("SupabaseJobsClient: query_jobs -> %s row(s).", len(rows))
        return [self._to_shared(row) for row in rows]
