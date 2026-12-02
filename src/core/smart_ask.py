"""
SmartAsk - the thinking layer that routes every user prompt to the right action.

Flow:
    question -> RouterAgent (think + optimize prompt + choose intent)
             -> normal   : direct LLM answer (no retrieval)
             -> rag      : MarketRAG hybrid search + cited answer
             -> database : Supabase filter query + cited answer
             -> tools    : registered tool dispatch (fallback: rag)

The response always reports the routing decision (intent, optimized_prompt,
reasoning, router latency) plus the usual answer telemetry (model, latency,
token usage merged across the router and answer LLM calls).
"""

import logging
import os
import time
from typing import Any, Dict, List, Optional

from openai import OpenAI

from src.agents.router_agent import TOOLS, RouterAgent
from src.data.supabase_jobs import SupabaseJobsClient
from src.rag.market_rag import MarketRAG

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"

GENERAL_SYSTEM_PROMPT = (
    "You are the Freelancer Assistant - a multi-agent system that connects the "
    "LLM to the freelancer jobs database.\n"
    "RULE 1 (highest priority): Respond in the SAME language as the user's "
    "message. An English message gets an English answer; an Arabic message gets "
    "an Arabic answer. Never mix languages.\n"
    "RULE 2: Be conversational. If the user shares or corrects personal "
    "information (name, profession, skills), acknowledge it naturally in one or "
    "two sentences. Do NOT list jobs and do NOT search anything unless the user "
    "explicitly asks to find or see jobs. Keep answers concise and friendly."
)

DB_SYSTEM_PROMPT = (
    "You are the Freelancer Assistant's database analyst. Use ONLY the job rows provided in "
    "the context to answer (counts, budgets, filters, listings). Cite every job "
    "you mention as [job_id]. If the rows do not contain the answer, say so "
    "plainly - never invent jobs, budgets, skills, or dates.\n"
    "RULE 1 (highest priority): Respond in the SAME language as the user's "
    "question (English -> English, Arabic -> Arabic)."
)


class SmartAsk:
    """Routes a raw user prompt to normal / rag / database / tools and answers."""

    def __init__(
            self,
            router: RouterAgent,
            market_rag: MarketRAG,
            jobs_client: Optional[SupabaseJobsClient] = None,
            llm_api_key: Optional[str] = None,
            llm_base_url: Optional[str] = None,
            llm_model: Optional[str] = None,
            llm_timeout: float = 120.0,
    ):
        self.router = router
        self.market_rag = market_rag
        self.jobs_client = jobs_client
        self.llm_model = llm_model or market_rag.llm_model

        api_key = llm_api_key or os.getenv("NVIDIA_LLM_API_KEY")
        base_url = llm_base_url or os.getenv("NVIDIA_BASE_URL", DEFAULT_BASE_URL)
        self._llm = None
        if api_key:
            try:
                self._llm = OpenAI(api_key=api_key, base_url=base_url,
                                   timeout=llm_timeout, max_retries=2)
            except Exception as e:
                logger.warning("SmartAsk: LLM client init failed (%s).", e)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def ask(self, question: str, history: Optional[List[Dict[str, str]]] = None,
            k: Optional[int] = None, temperature: Optional[float] = None,
            max_tokens: Optional[int] = None,
            thinking: Optional[bool] = None,
            user_facts: Optional[Dict[str, str]] = None,
            attachment: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Route + answer. Returns answer plus full routing telemetry.

        attachment: the chat endpoint passes the attached upload (when any) so
        tools can act on it directly; normal/rag/database answers get the CV
        context through user_facts + the profile note injected in routes.py.
        """
        started = time.perf_counter()
        route = self.router.route(question, history)
        intent = route.get("intent", "rag")
        optimized = route.get("optimized_prompt") or question

        result: Dict[str, Any] = {
            "intent": intent,
            "tool": route.get("tool"),
            "optimized_prompt": optimized,
            "routing_reasoning": route.get("reasoning", ""),
            "routed_by": route.get("routed_by", "rules"),
            "router_latency_ms": route.get("router_latency_ms", 0),
        }
        merged_usage = dict(route.get("usage") or {"prompt_tokens": 0,
                                                   "completion_tokens": 0,
                                                   "total_tokens": 0})

        if intent == "normal":
            ans = self._answer_general(optimized, history, temperature,
                                       max_tokens, thinking, user_facts=user_facts)
        elif intent == "database":
            ans = self._answer_database(route, optimized, k, temperature,
                                        max_tokens, thinking, user_facts=user_facts)
        elif intent == "tools":
            ans = self._answer_tools(route, optimized, history, k,
                                     temperature, max_tokens, thinking,
                                     attachment=attachment)
        else:  # rag
            ans = self.market_rag.ask_market(optimized, history, k,
                                             temperature, max_tokens, thinking,
                                             user_facts=user_facts)

        for key in ("answer", "sources", "retrieved", "model", "temperature", "thinking"):
            if key in ans:
                result[key] = ans[key]
        ans_usage = ans.get("usage") or {}
        for tk in ("prompt_tokens", "completion_tokens", "total_tokens"):
            merged_usage[tk] = merged_usage.get(tk, 0) + (ans_usage.get(tk) or 0)
        result["usage"] = merged_usage
        result["latency_ms"] = int((time.perf_counter() - started) * 1000)
        return result

    # ------------------------------------------------------------------
    # Action handlers
    # ------------------------------------------------------------------
    def _answer_general(self, prompt: str, history: Optional[List[Dict[str, str]]],
                        temperature, max_tokens, thinking,
                        user_facts: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        system_prompt = GENERAL_SYSTEM_PROMPT
        if user_facts:
            facts_line = "; ".join(f"{k}={v}" for k, v in user_facts.items())
            system_prompt += f"\n\nBackground about the user (may be outdated - if the user states new personal details, accept them as the current truth and never contradict them): {facts_line}. Use this background ONLY if relevant to the current question."
        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for h in (history or [])[-6:]:
            role = h.get("role")
            content = h.get("content")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": str(content)[:1000]})
        messages.append({"role": "user", "content": str(prompt)[:2000]})
        ans = self._complete(messages, temperature, max_tokens, thinking)
        ans.update({"sources": [], "retrieved": 0})
        return ans

    def _answer_database(self, route: Dict[str, Any], prompt: str, k,
                         temperature, max_tokens, thinking,
                         user_facts: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        filters = route.get("filters") or {}
        rows: List[Dict[str, Any]] = []
        if self.jobs_client is not None:
            try:
                rows = self.jobs_client.query_jobs(filters, limit=k or 10)
            except Exception as e:
                logger.warning("SmartAsk: database query failed (%s).", e)
                rows = []

        if not rows:
            return {
                "answer": ("No job posts matched those filters in the database. "
                           "Try widening the budget range or the date window."),
                "sources": [],
                "retrieved": 0,
                "model": self.llm_model,
                "temperature": temperature,
                "thinking": thinking,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }

        blocks: List[str] = []
        sources: List[Dict[str, Any]] = []
        for row in rows:
            jid = str(row.get("job_id") or "")
            blocks.append(
                f"[{jid}] {row.get('title', '')}\n"
                f"source={row.get('source', '')} | language={row.get('language', '')} | "
                f"budget_usd={row.get('budget_usd', '')} | pay_type={row.get('pay_type', '')} | "
                f"posted={row.get('posted_date', '')}\n"
                f"{str(row.get('description', ''))[:600]}"
            )
            src = {key: row.get(key) for key in ("job_id", "title", "source", "language",
                                                 "budget_usd", "pay_type", "client_country",
                                                 "posted_date", "job_url")}
            src["via"] = "database"
            sources.append(src)
        context_text = "\n\n".join(blocks)

        if self._llm is None:
            return {
                "answer": "LLM is not configured - here are the matching rows "
                          "from the database (see sources).",
                "sources": sources,
                "retrieved": len(sources),
                "model": self.llm_model,
                "temperature": temperature,
                "thinking": thinking,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }

        db_system = DB_SYSTEM_PROMPT
        if user_facts:
            facts_line = "; ".join(f"{k}={v}" for k, v in user_facts.items())
            db_system += f"\n\nBackground about the user (may be outdated - if the user states new personal details, accept them as the current truth): {facts_line}. Use this ONLY if relevant to the current question."
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": db_system},
            {"role": "user", "content": f"Job rows:\n{context_text}\n\nQuestion: {prompt}"},
        ]
        ans = self._complete(messages, temperature, max_tokens, thinking)
        ans.update({"sources": sources, "retrieved": len(sources)})
        return ans

    def _answer_tools(self, route: Dict[str, Any], prompt: str,
                      history: Optional[List[Dict[str, str]]], k,
                      temperature, max_tokens, thinking,
                      attachment: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        tool_name = route.get("tool")
        entry = TOOLS.get(tool_name) if tool_name else None
        if entry is None:
            logger.info("SmartAsk: tool %r not registered - falling back to rag.", tool_name)
            return self.market_rag.ask_market(prompt, history, k,
                                              temperature, max_tokens, thinking)
        try:
            try:
                # Newer tool signature: (prompt, filters, attachment).
                tool_result = entry["fn"](prompt, route.get("filters") or {},
                                          attachment)
            except TypeError:
                # Legacy 2-arg tools: (prompt, filters).
                tool_result = entry["fn"](prompt, route.get("filters") or {})
        except Exception as e:
            logger.warning("SmartAsk: tool %r failed (%s) - falling back to rag.", tool_name, e)
            return self.market_rag.ask_market(prompt, history, k,
                                              temperature, max_tokens, thinking)
        if isinstance(tool_result, dict) and tool_result.get("answer"):
            return {
                "answer": str(tool_result["answer"]),
                "sources": tool_result.get("sources", []),
                "retrieved": len(tool_result.get("sources", [])),
                "model": self.llm_model,
                "temperature": temperature,
                "thinking": thinking,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }
        return {
            "answer": str(tool_result),
            "sources": [],
            "retrieved": 0,
            "model": self.llm_model,
            "temperature": temperature,
            "thinking": thinking,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    def extract_facts(self, user_message: str, assistant_reply: str,
                      extra_context: Optional[str] = None) -> Dict[str, str]:
        """Extract durable personal facts from one exchange (long-term memory).

        extra_context: known CV/file data injected by the chat endpoint, so
        corrections like "no - the ones in my CV" resolve to the real values
        instead of extracting nothing.
        """
        if self._llm is None:
            return {}
        prompt = (
            "Extract durable personal facts about the USER from this exchange.\n"
            "Facts worth keeping: name, profession/job role, skills, location/country,\n"
            "languages spoken, budget preferences, work preferences.\n"
            "The user's LATEST statements override older facts - e.g. 'I am not X, I am Y' means the fact updates to Y.\n"
            "If the user refers to their attached CV/file and extracted CV data is\n"
            "given below, take the facts from that data instead of guessing.\n"
            "Values must be short plain text - never lists, arrays or JSON inside a value (use 'PHP, Laravel, Vue' style).\n"
            "Ignore transient requests and small talk. If there is nothing durable,\n"
            "return an empty object.\n"
            'Respond with ONLY JSON: {"facts": {"fact_name": "value", ...}}'
        )
        try:
            context_block = ""
            if extra_context:
                context_block = (f"\n\nExtracted CV/file data for reference: "
                                 f"{str(extra_context)[:800]}")
            response = self._llm.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content":
                        f"User said: {user_message[:1000]}\n\n"
                        f"Assistant replied: {assistant_reply[:1000]}"
                        f"{context_block}"},
                ],
                max_tokens=200,
                temperature=0.0,
                extra_body={"reasoning_effort": "low"},
            )
            import json as _json
            import re as _re
            raw = (response.choices[0].message.content or "")
            match = _re.search(r"\{.*\}", raw, _re.DOTALL)
            if not match:
                return {}
            data = _json.loads(match.group(0))
            facts = data.get("facts") if isinstance(data, dict) else None
            if not isinstance(facts, dict):
                return {}
            return {str(k)[:60]: str(v)[:300] for k, v in facts.items()
                    if str(k).strip() and str(v).strip()}
        except Exception as e:
            logger.warning("SmartAsk: fact extraction failed: %s", e)
            return {}

    # ------------------------------------------------------------------
    # Shared LLM helper (with thinking-flag fallback)
    # ------------------------------------------------------------------
    def _complete(self, messages: List[Dict[str, str]], temperature,
                  max_tokens, thinking) -> Dict[str, Any]:
        if self._llm is None:
            return {
                "answer": "LLM is not configured (NVIDIA_LLM_API_KEY missing).",
                "model": self.llm_model,
                "temperature": temperature,
                "thinking": thinking,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }
        temp = 0.3 if temperature is None else max(0.0, float(temperature))
        max_tok = int(max_tokens) if max_tokens else 2048
        extra_body: Dict[str, Any] = {"reasoning_effort": "low"}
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
            if "chat_template_kwargs" in extra_body:
                logger.warning("SmartAsk: thinking flag rejected - retrying without it.")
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
            "model": self.llm_model,
            "temperature": temp,
            "thinking": thinking,
            "usage": {
                "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
                "total_tokens": getattr(usage, "total_tokens", 0) or 0,
            },
        }