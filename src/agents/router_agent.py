"""
Router Agent - the thinking layer in front of every user prompt.

Given a raw user message it:
1. THINKS about what the user actually needs.
2. OPTIMIZES the prompt (rewrites it into a clean, self-contained query).
3. Chooses the correct action:
     - "normal"   : greetings / chitchat / general questions -> direct answer
     - "rag"      : job & market questions            -> hybrid market RAG
     - "database" : structured asks (counts, budgets, filters) -> Supabase query
     - "tools"    : future tools (register with register_tool())

Uses the OpenAI SDK directly against the NVIDIA endpoint (no LangChain) with a
strict JSON contract, and falls back to deterministic rule-based routing when
the LLM is unavailable or returns unparsable output.
"""

import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional

from openai import OpenAI

logger = logging.getLogger(__name__)

DEFAULT_ROUTER_MODEL = "mistralai/mistral-large-4-1t-a52b"
DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"

ROUTER_SYSTEM_PROMPT = (
    "You are the Router Agent of the Freelancer Assistant (a multi-agent system "
    "connected to the jobs database). "
    "Your ONLY job: think about the user's message and decide the single best "
    "action, and rewrite the message into an optimized query.\n"
    "Available actions (intent):\n"
    '- "normal": greetings, chitchat, thanks, or general-knowledge/opinion '
    "questions that need NO job data (e.g. 'hello', 'what is RAG?', 'who are you?').\n"
    '- "normal" ALSO covers personal statements and corrections: when the user '
    "shares or corrects personal details (e.g. 'my name is ...', 'I am not X, "
    "I am Y', 'I work with PHP and Laravel'), choose normal - the assistant "
    "acknowledges and remembers it. Mentioning a profession is NOT a job search.\n"
    '- "rag": ONLY when the user explicitly asks to find/see/search jobs or work, or asks about the freelance '
    "market (professions, skills, budgets, which job fits me, what is in demand). "
    "Rewrite the message into an effective job-search query: extract the role, "
    "skills, budget hints and recency hints.\n"
    '- "database": the question is best answered by a STRUCTURED query over the '
    "jobs table: counts, averages, min/max budget, or filters by source, language "
    "or posting date (e.g. 'how many jobs pay more than 1000 dollars?'). Fill "
    "'filters' and put search words in 'keywords'.\n"
    '- "tools": only if the request clearly matches one of the registered tools '
    "listed below. Registered tools: {tools_list}. If the list is empty or nothing "
    'matches, never choose tools.\n'
    "Rules:\n"
    "- Respond with ONLY a JSON object, no extra text, exactly this shape:\n"
    '{"intent": "normal|rag|database|tools", "tool": null, '
    '"optimized_prompt": "...", '
    '"filters": {"source": null, "language": null, "budget_min": null, '
    '"budget_max": null, "posted_after": null, "keywords": []}, '
    '"reasoning": "one short sentence"}\n'
    "- optimized_prompt: a clean, self-contained query in the SAME language as "
    "the user (Arabic stays Arabic, English stays English).\n"
    "- keywords: 2-6 lowercase single-word search terms.\n"
    "- Use null for every unknown filter field; budget fields are numbers in USD."
    "- When in doubt between normal and rag, choose normal: a conversational "
    "reply never wastes the user's time with unwanted listings."
)

VALID_INTENTS = ("normal", "rag", "database", "tools")

# ---------------------------------------------------------------------------
# Tools registry - extend later with register_tool(name, description, fn).
# Each fn receives (optimized_prompt: str, filters: dict) and returns either a
# plain string or a dict with at least {"answer": str}.
# ---------------------------------------------------------------------------
TOOLS: Dict[str, Dict[str, Any]] = {}

# Compact tool docs injected at startup from the Supabase tools_registry
# table (src/tools/registry.py) - richer than the in-memory TOOLS map.
_REGISTRY_PROMPT: Optional[str] = None


def set_tools_prompt(text: Optional[str]) -> None:
    """Publish the registry-built tool list for the router system prompt."""
    global _REGISTRY_PROMPT
    _REGISTRY_PROMPT = (text or "").strip() or None


def register_tool(name: str, description: str, fn) -> None:
    """Register a tool so the Router Agent can route prompts to it."""
    TOOLS[name] = {"description": description, "fn": fn}
    logger.info("RouterAgent: tool registered: %s", name)


def _tools_list_text() -> str:
    if _REGISTRY_PROMPT:
        return _REGISTRY_PROMPT
    if not TOOLS:
        return "(none registered yet)"
    return "; ".join(f"{n}: {t['description']}" for n, t in TOOLS.items())


class RouterAgent:
    """
    LLM-powered intent router + prompt optimizer with a deterministic fallback.
    Not a pipeline BaseAgent - it runs ONCE per user prompt, before any action.
    """

    def __init__(
            self,
            name: str = "Router_NVIDIA",
            api_key: Optional[str] = None,
            base_url: Optional[str] = None,
            model_name: str = DEFAULT_ROUTER_MODEL,
            temperature: float = 0.1,
            max_tokens: int = 512,
            reasoning_effort: str = "low",
            timeout: float = 45.0,
    ):
        self.name = name
        self.api_key = api_key or os.getenv("NVIDIA_LLM_API_KEY")
        self.base_url = base_url or os.getenv("NVIDIA_BASE_URL", DEFAULT_BASE_URL)
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.timeout = timeout

        self._client = None
        if self.api_key:
            try:
                self._client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url,
                    timeout=timeout,
                    max_retries=0,
                )
                logger.info("RouterAgent: initialized %s via the NVIDIA API.", model_name)
            except Exception as e:
                logger.warning("RouterAgent: OpenAI client init failed (%s).", e)
                self._client = None
        else:
            logger.warning("RouterAgent: NVIDIA_LLM_API_KEY missing - using rule-based routing only.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def route(self, question: str,
              history: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
        """
        Route one user message. Returns:
            {intent, tool, optimized_prompt, filters, reasoning,
             router_latency_ms, usage, router_model, routed_by}
        """
        started = time.perf_counter()
        route: Dict[str, Any]
        if self._client is not None:
            try:
                route = self._route_llm(question, history)
            except Exception as e:
                logger.warning("RouterAgent: LLM routing failed (%s) - rule-based fallback.", e)
                route = self._rule_based(question)
        else:
            route = self._rule_based(question)
        route["router_latency_ms"] = int((time.perf_counter() - started) * 1000)
        return route

    # ------------------------------------------------------------------
    # LLM routing
    # ------------------------------------------------------------------
    def _route_llm(self, question: str,
                   history: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": ROUTER_SYSTEM_PROMPT.replace("{tools_list}", _tools_list_text())}
        ]
        for h in (history or [])[-2:]:
            role = h.get("role")
            content = h.get("content")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": str(content)[:500]})
        messages.append({"role": "user", "content": str(question)[:2000]})

        response = self._client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            extra_body={"reasoning_effort": self.reasoning_effort},
        )
        raw = (response.choices[0].message.content or "").strip()
        route = self._parse_route(raw, question)
        usage = getattr(response, "usage", None)
        route["usage"] = {
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "total_tokens": getattr(usage, "total_tokens", 0) or 0,
        }
        route["router_model"] = self.model_name
        route["routed_by"] = "llm"
        return route

    def _parse_route(self, raw: str, question: str) -> Dict[str, Any]:
        """Parse + validate the router JSON; fall back to rules on any problem."""
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            raise ValueError("no JSON object in router output")
        data = json.loads(match.group(0))
        intent = str(data.get("intent", "")).strip().lower()
        if intent not in VALID_INTENTS:
            raise ValueError(f"invalid intent: {intent!r}")

        tool = data.get("tool")
        if intent == "tools" and (not tool or tool not in TOOLS):
            # Tool not (yet) registered - degrade gracefully to rag.
            route = self._rule_based(question)
            route["reasoning"] = (
                f"Tool {tool!r} is not registered yet - fell back to job search."
            )
            return route

        filters = data.get("filters") or {}
        if not isinstance(filters, dict):
            filters = {}
        keywords = filters.get("keywords") or []
        if isinstance(keywords, str):
            keywords = [keywords]
        filters["keywords"] = [str(k).lower().strip() for k in keywords if str(k).strip()][:6]
        if intent == "tools":
            filters = {}

        return {
            "intent": intent,
            "tool": tool if intent == "tools" else None,
            "optimized_prompt": str(data.get("optimized_prompt") or question).strip()[:1000],
            "filters": filters,
            "reasoning": str(data.get("reasoning") or "").strip()[:300],
        }

    # ------------------------------------------------------------------
    # Deterministic fallback (no LLM)
    # ------------------------------------------------------------------
    def _rule_based(self, question: str) -> Dict[str, Any]:
        low = (question or "").lower().strip()
        greetings = (
            "hi", "hello", "hey", "good morning", "good evening",
            "how are you", "who are you", "thanks", "thank you",
            "\u0645\u0631\u062d\u0628\u0627", "\u0627\u0647\u0644\u0627", "\u0627\u0644\u0633\u0644\u0627\u0645",
            "\u0643\u064a\u0641 \u062d\u0627\u0644\u0643", "\u0634\u0643\u0631\u0627",
        )
        if low in greetings or (len(low.split()) <= 3 and any(g in low for g in greetings)):
            intent = "normal"
        elif re.search(
                r"\b(how many|count|average|avg|min|max|total|sum|filter|more than|"
                r"less than|above|below|at least|at most|budget)\b", low):
            intent = "database"
        else:
            # Default for a market assistant: treat the message as a job search.
            intent = "rag"

        keywords: List[str] = []
        if intent in ("rag", "database"):
            stop = {
                "the", "and", "for", "with", "this", "that", "want", "talk",
                "help", "can", "you", "your", "about", "from", "into", "would",
                "could", "should", "have", "has", "are", "was", "will", "who",
                "what", "when", "how", "why", "job", "jobs", "work", "need",
                "looking", "like", "some", "any", "get", "give", "make", "apply",
            }
            for tok in re.findall(r"[a-z0-9]{3,}", low):
                if tok not in stop and tok not in keywords:
                    keywords.append(tok)
            keywords = keywords[:6]

        return {
            "intent": intent,
            "tool": None,
            "optimized_prompt": question.strip()[:1000],
            "filters": {
                "source": None, "language": None, "budget_min": None,
                "budget_max": None, "posted_after": None, "keywords": keywords,
            },
            "reasoning": "Rule-based routing (LLM router unavailable).",
            "router_model": None,
            "routed_by": "rules",
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }