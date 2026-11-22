"""
Planning Agent powered by NVIDIA Mistral Large 4 (cloud via the NVIDIA API).

Uses the OpenAI SDK directly (no LangChain) with a JSON structured-output
prompt, and falls back to deterministic rule-based planning when the LLM
is unavailable or returns anything unparsable.

Responsibilities:
1. Analyze the user's query.
2. Review the snippets of retrieved documents.
3. Decide the MINIMAL number of documents needed to answer accurately.
4. Fallback to rule-based logic if the LLM is unavailable.

This design prevents token wastage and improves answer precision.
"""

import asyncio
import json
import logging
import os
from typing import Any, Dict, Optional

from openai import OpenAI

from src.agents.base import BaseAgent
from src.models.schemas import Query, AgentResponse, PlanOutput

logger = logging.getLogger(__name__)

DEFAULT_PLANNER_MODEL = "mistralai/mistral-large-4-1t-a52b"
DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"

PLANNER_SYSTEM_PROMPT = (
    "You are a precise RAG Planning Agent. Your ONLY task is to decide the "
    "MINIMUM number of documents needed to answer the user's query.\n"
    "Rules:\n"
    "- Simple, factual questions (e.g., 'What is AI?') -> 1 or 2 docs.\n"
    "- Complex, analytical questions -> 4 to 6 docs.\n"
    "- Never exceed 10 docs.\n"
    "- Respond with ONLY a JSON object, no extra text, in this exact shape:\n"
    '{"num_docs_needed": <integer 0-10>, "reasoning": "<short explanation>"}'
)


class PlannerAgent(BaseAgent):
    """
    The Planning Agent powered by NVIDIA Mistral Large 4 (cloud via the NVIDIA API).

    Uses the OpenAI SDK directly (no LangChain - see the Python 3.14 note in
    docs/development.md) with a JSON structured-output prompt, and a
    deterministic rule-based fallback when the LLM is unavailable.
    """

    def __init__(
            self,
            name: str,
            api_key: Optional[str] = None,
            base_url: Optional[str] = None,
            model_name: str = DEFAULT_PLANNER_MODEL,
            temperature: float = 0.2,
            max_tokens: int = 1024,
            reasoning_effort: str = "low",
            timeout: float = 60.0,
    ):
        """
        Initialize the Planner Agent with the NVIDIA Mistral Large 4 cloud model.

        Args:
            name: Agent identifier (e.g., "Planner_NVIDIA").
            api_key: NVIDIA API key. Reads from NVIDIA_LLM_API_KEY env if None.
            base_url: NVIDIA OpenAI-compatible endpoint (integrate.api.nvidia.com).
            model_name: The chat model ID used for planning.
            temperature: Low temperature for consistent, deterministic outputs.
            max_tokens: Headroom - reasoning models may emit thinking tokens first.
            reasoning_effort: Reasoning effort hint ("low" keeps planning fast).
            timeout: Per-request timeout in seconds.
        """
        super().__init__(name)

        # Read credentials from environment variables if not provided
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
                # The NVIDIA endpoint uses the OpenAI SDK format, so we point an
                # OpenAI client at the NVIDIA integrate API.
                self._client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url,
                    timeout=timeout,
                    max_retries=0,  # deterministic timing: our fallback logic handles failures
                )
                logger.info("PlannerAgent: Successfully initialized %s via the NVIDIA API.", model_name)
            except Exception as e:
                logger.error("PlannerAgent: Failed to init LLM: %s. Falling back to rule-based.", e)
                self._client = None
        else:
            logger.warning("PlannerAgent: No NVIDIA_LLM_API_KEY found. Running in RULE-BASED mode.")

    def _rule_based_plan(self, query: Query, total_retrieved: int) -> PlanOutput:
        """
        Fallback heuristic logic (No LLM required).

        Decision Rules:
        - Very short query (< 30 chars): Use 1-2 docs.
        - Very long query (> 150 chars): Use 4-6 docs (needs more context).
        - Medium query: Use the default 3 docs.
        """
        query_len = len(query.text)

        if total_retrieved == 0:
            return PlanOutput(
                num_docs_needed=0,
                reasoning="No documents were retrieved from the vector database.",
                decision_source="rule_based"
            )

        if query_len < 30:
            num_docs = min(2, total_retrieved)
            reasoning = "Short and simple query. Minimal context is sufficient."
        elif query_len > 150:
            num_docs = min(6, total_retrieved)
            reasoning = "Long and complex query. Extensive context is required."
        else:
            num_docs = min(3, total_retrieved)
            reasoning = "Moderate query length. Using the default number of documents."

        # Ensure we never ask for more than what we actually have
        num_docs = max(1, num_docs) if total_retrieved > 0 else 0

        return PlanOutput(
            num_docs_needed=num_docs,
            reasoning=reasoning,
            decision_source="rule_based"
        )

    def _plan_with_llm(self, query: Query, total_retrieved: int, snippets_text: str) -> PlanOutput:
        """
        Synchronous LLM planning call (runs inside a worker thread).

        Asks for a strict JSON object and parses it defensively; any failure
        raises so the caller can fall back to rule-based planning.
        """
        response = self._client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"User Query: {query.text}\n\n"
                        f"Total Retrieved Documents Count: {total_retrieved}\n\n"
                        f"Relevant Snippets (Top 5):\n{snippets_text}\n\n"
                        "Based on the above, what is the optimal number of documents to use?"
                    ),
                },
            ],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            extra_body={"reasoning_effort": self.reasoning_effort},
        )

        content = (response.choices[0].message.content or "").strip()
        start, end = content.find("{"), content.rfind("}")
        if start == -1 or end <= start:
            raise ValueError(f"No JSON object in planner response: {content[:120]}")

        data = json.loads(content[start : end + 1])
        # Clamp to the PlanOutput schema bounds before validation
        num_docs = max(0, min(int(data.get("num_docs_needed", 3)), 10))
        return PlanOutput(
            num_docs_needed=num_docs,
            reasoning=str(data.get("reasoning", "")),
            decision_source="llm",
        )

    async def process(self, query: Query, shared_context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """
        Main execution logic for the Planner Agent.

        Steps:
        1. Fetch the retrieved documents from the shared_context.
        2. If no docs or no LLM -> Use rule-based.
        3. Else -> LLM JSON planning (worker thread), defensive parsing.
        4. Store the decision back into shared_context for the Reasoner.
        """
        try:
            retrieved_docs = (shared_context or {}).get("retrieved_docs", [])
            total_retrieved = len(retrieved_docs)

            # Step 2: Handle edge cases (no docs or no LLM)
            if total_retrieved == 0:
                plan = self._rule_based_plan(query, 0)
                logger.info("Planner: No documents available. Set to 0.")
            elif self._client is None:
                plan = self._rule_based_plan(query, total_retrieved)
                logger.info("Planner: Using rule-based logic (LLM unavailable). Chose %s docs.", plan.num_docs_needed)
            else:
                # Step 3: ---------- LLM planning with JSON structured output ----------
                try:
                    # Prepare a summary of the top 5 documents to save tokens.
                    snippets = []
                    for i, doc in enumerate(retrieved_docs[:5]):
                        text = doc.get("text", "")[:200].replace("\n", " ")
                        snippets.append(f"Doc {i + 1}: {text}...")
                    snippets_text = "\n".join(snippets) if snippets else "No snippets available."

                    # Network call -> worker thread so the event loop is not blocked.
                    plan = await asyncio.wait_for(
                        asyncio.to_thread(
                            self._plan_with_llm,
                            query,
                            total_retrieved,
                            snippets_text,
                        ),
                        timeout=self.timeout + 10,
                    )

                    # Safety clamp: ensure the number is within [0, total_retrieved]
                    plan.num_docs_needed = max(0, min(int(plan.num_docs_needed), total_retrieved))
                    plan.decision_source = "llm"

                    logger.info("Planner: LLM decided to use %s docs. Reason: %s", plan.num_docs_needed, plan.reasoning)

                except Exception as llm_err:
                    # Fallback to rule-based if the LLM call fails for any reason
                    logger.error("Planner: LLM call failed (%s). Falling back to rule-based.", llm_err)
                    plan = self._rule_based_plan(query, total_retrieved)

            # Step 4: Share the decision with the rest of the pipeline.
            if shared_context is not None:
                shared_context["num_docs_needed"] = plan.num_docs_needed
                shared_context["planner_reasoning"] = plan.reasoning
                shared_context["planner_decision_source"] = plan.decision_source

            # Step 5: Return the standardized response for logging and monitoring.
            return AgentResponse(
                agent_name=self.name,
                success=True,
                data=plan.model_dump(),
                metadata={
                    "decision_source": plan.decision_source,
                    "total_retrieved": total_retrieved,
                    "num_docs_needed": plan.num_docs_needed,
                },
            )

        except Exception as e:
            # Catch any catastrophic errors (e.g., memory issues, type mismatches)
            logger.exception("PlannerAgent crashed unexpectedly: %s", str(e))
            return AgentResponse(
                agent_name=self.name,
                success=False,
                error=f"Planning failed: {str(e)}"
            )