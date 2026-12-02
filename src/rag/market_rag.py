"""
Market RAG: connects the Supabase `jobs` table to the retrieval + LLM stack.

Flow:
1. build_index(): fetch jobs from Supabase, embed new/changed ones with the
   shared NVIDIA cloud embeddings, and index them in a dedicated local
   ChromaDB collection (`market_jobs` at ./data/chroma_market).
2. ask_market(): embed the question, retrieve the top-k jobs, build a context
   of job cards, and answer with the NVIDIA chat model - always citing the
   job_ids used and never inventing jobs.

The database stays the source of truth; the local index is derived and can be
rebuilt at any time without code changes. Embedding is one request per text
(the NVIDIA endpoint rejects multi-text batches), and a manifest file makes
rebuilds incremental: only new or changed jobs are re-embedded.
"""

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI

from src.core.vector_store import create_vector_store

logger = logging.getLogger(__name__)

DEFAULT_MARKET_MODEL = "mistralai/mistral-large-4-1t-a52b"
DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"

MARKET_SYSTEM_PROMPT = (
    "You are a freelance-market analyst assistant for freelancers.\n"
    "'RULE 1 (highest priority): Respond in the SAME language as the user's question. An English question gets an English answer; an Arabic question gets an Arabic answer. Never mix languages.\n"
    "Use ONLY the job posts provided in the context. Cite every job you use as [job_id] inside the answer.\n"
    "If the user explicitly asks to find or see jobs (for example 'find me jobs', 'which jobs fit me?'), present the most relevant matching job posts from the context with their job_id, title, budget, pay type, and link, and briefly explain why each fits.\n"
    "If the user is merely talking about themselves, correcting personal details, or chatting, respond conversationally and do NOT list jobs.\n"
    "Only say that nothing was found if NO job post in the context is relevant - never invent jobs, budgets, skills, or dates."
)

# Hints that the question is about the user's own profile/skills. When one of
# these appears and we know the user's skills (long-term memory), the retrieval
# query is seeded with them - a bare "best job based on my skills" query carries
# no skills, so it would otherwise retrieve nothing skill-specific.
_USER_PROFILE_HINTS = (
    "my skill", "my cv", "my resume", "my profile", "my experience",
    "for me", "based on my", "suitable for me", "fit me", "matches me",
    "مهاراتي", "سيرتي", "مناسب لي", "خبرتي",
)


def _mentions_user_profile(question: str) -> bool:
    low = (question or "").lower()
    return any(hint in low for hint in _USER_PROFILE_HINTS)


class MarketRAG:
    """
    Retrieval-augmented market Q&A over the Supabase `jobs` table.

    - Index: dedicated persistent ChromaDB collection, embeddings injected
      (shared NVIDIA cloud client).
    - Answers: NVIDIA chat model with job-card context, [job_id] citations,
      bilingual (Arabic/English), conversation history supported.
    """

    def __init__(
        self,
        jobs_client,
        embeddings,
        llm_api_key: Optional[str] = None,
        llm_base_url: str = DEFAULT_BASE_URL,
        llm_model: str = DEFAULT_MARKET_MODEL,
        persist_directory: str = "./data/chroma_market",
        collection_name: str = "market_jobs",
        k_default: int = 8,
        llm_timeout: float = 120.0,
        reasoning_effort: str = "low",
        temperature: float = 0.3,
    ):
        """
        Args:
            jobs_client: A SupabaseJobsClient (or anything with fetch_jobs()).
            embeddings: Shared embedding client (NVIDIAEmbeddings).
            llm_api_key: NVIDIA API key for answers. Falls back to NVIDIA_LLM_API_KEY.
            llm_base_url / llm_model: NVIDIA chat endpoint and model.
            persist_directory: Local ChromaDB directory for the market index.
            collection_name: Chroma collection name.
            k_default: Default number of jobs retrieved per question (8).
            llm_timeout: Per-request LLM timeout in seconds.
            reasoning_effort: Reasoning effort hint ("low" keeps market answers fast).
            temperature: Default sampling temperature for market answers.
        """
        self.jobs_client = jobs_client
        self.embeddings = embeddings
        self.k_default = k_default
        self.auto_sync = os.getenv("MARKET_AUTO_SYNC", "true").strip().lower() in ("1", "true", "yes", "on")
        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name
        self.llm_model = llm_model
        self.llm_timeout = llm_timeout
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature

        # Answer LLM (optional: without a key, ask_market still returns sources)
        llm_key = llm_api_key or os.getenv("NVIDIA_LLM_API_KEY")
        self._llm = None
        if llm_key:
            self._llm = OpenAI(
                api_key=llm_key,
                base_url=llm_base_url,
                timeout=llm_timeout,
                max_retries=2,  # survive transient connection drops on flaky networks
            )
        else:
            logger.warning("MarketRAG: no NVIDIA_LLM_API_KEY - answers will return sources only.")

        # Dedicated persistent index (separate from the generic rag_documents)
        self._store = create_vector_store(
            persist_directory=persist_directory,
            collection_name=collection_name,
            embeddings=embeddings,
            reset_db=False,
        )

        # Manifest: job_id -> md5(job text); makes rebuilds incremental.
        # One manifest PER VECTOR BACKEND (chroma/qdrant) - switching databases
        # must not let the new (empty) store be skipped as "unchanged".
        _vdb = (os.getenv("VECTOR_DB") or "chroma").strip().lower()
        if _vdb in ("", "chroma"):
            self._manifest_path = self.persist_directory / "manifest.json"
        else:
            self._manifest_path = self.persist_directory / f"manifest_{_vdb}.json"
        self._manifest: Dict[str, str] = {}
        if self._manifest_path.exists():
            try:
                self._manifest = json.loads(self._manifest_path.read_text(encoding="utf-8"))
            except Exception as e:
                logger.warning("MarketRAG: manifest unreadable (%s) - starting fresh.", e)
                self._manifest = {}

        logger.info(
            "MarketRAG: ready (indexed=%s, model=%s, dir=%s).",
            self._store.count(),
            self.llm_model,
            self.persist_directory,
        )

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------
    @staticmethod
    def _job_text(job: Dict[str, Any]) -> str:
        """Build the embeddable text for one job."""
        skills = ", ".join(job.get("skills") or [])
        parts = [job.get("title") or ""]
        if job.get("description"):
            parts.append(str(job["description"])[:2000])
        if skills:
            parts.append(f"Skills: {skills}")
        if job.get("client_country"):
            parts.append(f"Client country: {job['client_country']}")
        return "\n".join(p for p in parts if p).strip()

    @staticmethod
    def _job_meta(job: Dict[str, Any]) -> Dict[str, Any]:
        """Chroma-safe metadata for one job (no None values)."""

        def s(value: Any, limit: int = 300) -> str:
            return "" if value is None else str(value)[:limit]

        budget = job.get("budget_usd")
        return {
            "job_id": s(job.get("job_id")),
            "source": s(job.get("source")),
            "title": s(job.get("title")),
            "language": s(job.get("language")),
            "budget_usd": float(budget) if isinstance(budget, (int, float)) else 0.0,
            "pay_type": s(job.get("pay_type")),
            "client_country": s(job.get("client_country")),
            "posted_date": s(job.get("posted_date")),
            "job_url": s(job.get("job_url")),
        }

    def build_index(self, data: Optional[List[Dict[str, Any]]] = None,
                    limit: Optional[int] = None, reset: bool = False) -> Dict[str, Any]:
        """
        Fetch jobs and index the new/changed ones.

        Args:
            data: Pre-fetched shared-format jobs (skips the Supabase fetch).
            limit: Optional cap on fetched rows.
            reset: True = wipe the local index and start fresh.

        Returns:
            {fetched, embedded, unchanged, total_indexed}
        """
        if reset:
            logger.warning("MarketRAG: resetting index at %s...", self.persist_directory)
            self._store = create_vector_store(
                persist_directory=str(self.persist_directory),
                collection_name=self.collection_name,
                embeddings=self.embeddings,
                reset_db=True,
            )
            self._manifest = {}

        jobs = data if data is not None else self.jobs_client.fetch_jobs(limit=limit)

        to_add: List[Dict[str, Any]] = []
        changed_ids: List[str] = []
        pending: Dict[str, str] = {}  # jid -> digest, applied AFTER embedding
        embedded = 0
        unchanged = 0

        for job in jobs:
            jid = str(job.get("job_id") or "")
            if not jid:
                continue
            text = self._job_text(job)
            digest = hashlib.md5(text.encode("utf-8")).hexdigest()
            if self._manifest.get(jid) == digest:
                unchanged += 1
                continue
            if jid in self._manifest:
                changed_ids.append(jid)
            to_add.append({"id": jid, "text": text, "metadata": self._job_meta(job)})
            pending[jid] = digest

        if changed_ids:
            try:
                if hasattr(self._store, "delete_ids"):
                    self._store.delete_ids(changed_ids)
                else:
                    self._store.vector_store.delete(ids=changed_ids)
            except Exception as e:
                logger.warning("MarketRAG: could not delete changed ids: %s", e)

        total_new = len(to_add)
        batch: List[Dict[str, Any]] = []
        for i, doc in enumerate(to_add, 1):
            # One embedding request per text (NVIDIA rejects multi-text batches),
            # but writes are BATCHED (32) - one cloud round trip per batch.
            batch.append(doc)
            if len(batch) >= 32 or i == total_new:
                self._store.add_documents(batch)
                embedded += len(batch)
                # Mark ONLY successfully embedded jobs as done, then persist -
                # the sync is resumable if it is interrupted.
                for doc in batch:
                    jid = doc["id"]
                    if jid in pending:
                        self._manifest[jid] = pending[jid]
                logger.info("MarketRAG: embedded %s/%s new job(s)...", i, total_new)
                self._manifest_path.parent.mkdir(parents=True, exist_ok=True)
                self._manifest_path.write_text(
                    json.dumps(self._manifest, ensure_ascii=False), encoding="utf-8"
                )
                batch = []

        self._manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self._manifest_path.write_text(
            json.dumps(self._manifest, ensure_ascii=False), encoding="utf-8"
        )

        result = {
            "fetched": len(jobs),
            "embedded": embedded,
            "unchanged": unchanged,
            "total_indexed": self._store.count(),
        }
        logger.info("MarketRAG: build_index done %s", result)
        return result

    def _ensure_index(self) -> None:
        """Build the index on first use if it is still empty."""
        if self._store.count() == 0:
            logger.info("MarketRAG: empty index - building from Supabase...")
            self.build_index()

    def _sync_index(self) -> None:
        """Index any jobs that arrived in the DB after the last build."""
        try:
            total = self.jobs_client.count_jobs()
        except Exception as e:
            logger.warning("MarketRAG: sync check failed (count_jobs): %s", e)
            return
        indexed = self._store.count()
        if total <= indexed:
            return
        logger.info("MarketRAG: %s DB row(s) vs %s indexed - syncing new jobs...", total, indexed)
        self.build_index()

    @staticmethod
    def _extract_keywords(question: str) -> List[str]:
        """Simple keyword extraction for the DB keyword-search channel."""
        stop = {
            "the", "and", "for", "with", "this", "that", "want", "talk", "help",
            "can", "you", "your", "about", "from", "into", "would", "could",
            "should", "have", "has", "are", "was", "will", "who", "what", "when",
            "how", "why", "job", "jobs", "work", "need", "looking", "like",
            "some", "any", "get", "give", "make", "using", "use", "apply",
            "there", "does", "did", "much", "many", "more", "most",
        }
        keywords: List[str] = []
        for tok in re.findall(r"[A-Za-z0-9]{3,}", question):
            low = tok.lower()
            if low in stop:
                continue
            if low not in keywords:
                keywords.append(low)
            if low.endswith("s") and len(low) > 3 and low[:-1] not in keywords:
                keywords.append(low[:-1])
        return keywords[:6]

    # ------------------------------------------------------------------
    # Asking
    # ------------------------------------------------------------------
    def ask_market(self, question: str, history: Optional[List[Dict[str, str]]] = None,
                   k: Optional[int] = None, temperature: Optional[float] = None,
                   max_tokens: Optional[int] = None,
                   thinking: Optional[bool] = None,
                   user_facts: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """
        Answer a market question from the indexed job posts.

        Args:
            temperature: Sampling temperature override (defaults to self.temperature).
            max_tokens: Max answer tokens override (default 2048).
            thinking: Thinking/reasoning toggle for reasoning-capable models.

        Returns:
            {answer, sources, retrieved, model, temperature, thinking, latency_ms, usage}
        """
        started = time.perf_counter()
        if self.auto_sync:
            self._sync_index()
        else:
            self._ensure_index()
        top_k = k or self.k_default

        # ---- channel 1: semantic search over the local index ----
        # Seed the retrieval query with the user's skills when the question is
        # about their own profile ("best job based on my skills"). The answer
        # prompt gets the facts either way, but retrieval needs them spelled
        # out (strip the "(from ...)" freshness stamp first).
        search_question = question
        skills_fact = re.sub(r"\s*\(from [\d-]+\)\s*$", "",
                             str((user_facts or {}).get("skills") or ""))
        if skills_fact and _mentions_user_profile(question):
            search_question = f"{question} skills: {skills_fact}"
        cards: List[Dict[str, Any]] = []
        seen_ids = set()
        for doc in self._store.search(search_question, top_k=top_k):
            meta = doc.metadata or {}
            jid = str(meta.get("job_id", doc.id))
            if jid in seen_ids:
                continue
            seen_ids.add(jid)
            cards.append({
                "job_id": jid,
                "title": meta.get("title", ""),
                "source": meta.get("source", ""),
                "language": meta.get("language", ""),
                "budget_usd": meta.get("budget_usd"),
                "pay_type": meta.get("pay_type", ""),
                "client_country": meta.get("client_country", ""),
                "posted_date": meta.get("posted_date", ""),
                "job_url": meta.get("job_url", ""),
                "relevance": round(doc.score or 0.0, 4),
                "via": "semantic",
                "text": doc.text,
            })

        # ---- channel 2: keyword search straight against Supabase ----
        keywords = self._extract_keywords(question)
        if keywords and self.jobs_client is not None:
            try:
                rows = self.jobs_client.search_jobs(keywords, limit=top_k)
            except Exception as e:
                logger.warning("MarketRAG: keyword search failed: %s", e)
                rows = []
            for row in rows:
                jid = str(row.get("job_id") or "")
                if not jid or jid in seen_ids:
                    continue
                seen_ids.add(jid)
                cards.append({
                    "job_id": jid,
                    "title": row.get("title", ""),
                    "source": row.get("source", ""),
                    "language": row.get("language", ""),
                    "budget_usd": row.get("budget_usd"),
                    "pay_type": row.get("pay_type", ""),
                    "client_country": row.get("client_country", ""),
                    "posted_date": row.get("posted_date", ""),
                    "job_url": row.get("job_url", ""),
                    "relevance": None,
                    "via": "keyword",
                    "text": self._job_text(row)[:800],
                })

        cards = cards[:top_k]

        context_blocks: List[str] = []
        sources: List[Dict[str, Any]] = []
        for card in cards:
            jid = card["job_id"]
            context_blocks.append(
                f"[{jid}] {card['title']}\n"
                f"source={card['source']} | language={card['language']} | "
                f"budget_usd={card['budget_usd']} | pay_type={card['pay_type']} | "
                f"client_country={card['client_country']} | posted={card['posted_date']}\n"
                f"{card['text'][:800]}"
            )
            src = {k: card[k] for k in ("job_id", "title", "source", "language",
                                        "budget_usd", "pay_type", "client_country",
                                        "posted_date", "job_url")}
            src["via"] = card["via"]
            if card["relevance"] is not None:
                src["relevance"] = card["relevance"]
            sources.append(src)
        context_text = "\n\n".join(context_blocks) if context_blocks else "No job posts available."
        system_content = MARKET_SYSTEM_PROMPT
        if user_facts:
            facts_line = "; ".join(f"{k}={v}" for k, v in user_facts.items())
            system_content += f"\n\nBackground about the user (may be outdated - if the user states new personal details, accept them as the current truth): {facts_line}. Use this ONLY if relevant to the current question."
        messages: List[Dict[str, str]] = [{"role": "system", "content": system_content}]
        for h in (history or [])[-6:]:
            role = h.get("role")
            content = h.get("content")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": str(content)[:2000]})
        messages.append({
            "role": "user",
            "content": f"Job posts:\n{context_text}\n\nQuestion: {question}",
        })

        if self._llm is None:
            return {
                "answer": "LLM is not configured (NVIDIA_LLM_API_KEY missing). "
                          "Here are the retrieved job posts:",
                "sources": sources,
                "retrieved": len(sources),
                "model": self.llm_model,
                "latency_ms": int((time.perf_counter() - started) * 1000),
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }

        temp = self.temperature if temperature is None else max(0.0, float(temperature))
        max_tok = int(max_tokens) if max_tokens else 2048
        extra_body: Dict[str, Any] = {"reasoning_effort": self.reasoning_effort}
        if thinking is True:
            extra_body["chat_template_kwargs"] = {"thinking": True}
        elif thinking is False:
            extra_body["chat_template_kwargs"] = {"thinking": False}

        try:
            response = self._llm.chat.completions.create(
                model=self.llm_model,
                messages=messages,
                max_tokens=max_tok,
                temperature=temp,
                extra_body=extra_body,
            )
        except Exception:
            # Some models reject chat_template_kwargs - retry without it.
            if "chat_template_kwargs" in extra_body:
                logger.warning("MarketRAG: thinking flag rejected by model - retrying without it.")
                extra_body.pop("chat_template_kwargs")
                response = self._llm.chat.completions.create(
                    model=self.llm_model,
                    messages=messages,
                    max_tokens=max_tok,
                    temperature=temp,
                    extra_body=extra_body,
                )
            else:
                raise

        answer = (response.choices[0].message.content or "").strip()
        usage = getattr(response, "usage", None)
        return {
            "answer": answer or "No answer was generated.",
            "sources": sources,
            "retrieved": len(sources),
            "model": self.llm_model,
            "temperature": temp,
            "thinking": thinking,
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "usage": {
                "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
                "total_tokens": getattr(usage, "total_tokens", 0) or 0,
            },
        }

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------
    def status(self) -> Dict[str, Any]:
        """Current market RAG status (for /v1/market/status)."""
        return {
            "ready": self._llm is not None,
            "indexed": self._store.count(),
            "llm_model": self.llm_model,
            "embedding_model": getattr(self.embeddings, "model_name", "nvidia/nemotron-3.5-embed-8b"),
            "persist_directory": str(self.persist_directory),
        }