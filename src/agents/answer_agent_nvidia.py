"""
Cloud Answer Agent backed by the NVIDIA API (OpenAI-compatible chat endpoint).

Model   : mistralai/mistral-large-4-1t-a52b (configurable via ANSWER_MODEL)
Endpoint: https://integrate.api.nvidia.com/v1/chat/completions
Auth    : NVIDIA_LLM_API_KEY environment variable (or explicit api_key)

This agent REPLACES the local Gemma 2 2B answer agent, which is now a
DISABLED legacy layer (see src/agents/answer_agent_local.py and
docs/development.md -> "Local LLM layer (disabled)"). No local model
downloads happen: all LLM inference runs in the NVIDIA cloud.

Behavior contract (identical to the previous local agent):
- Reads `final_context` from shared_context (written by the Reasoner).
- Answers ONLY from the provided context, in Persian/Farsi.
- Returns AgentResponse; stream() yields ~10-char chunks.
"""

import asyncio
import logging
import os
from typing import AsyncGenerator, Dict, Any, Optional

from openai import OpenAI

from src.agents.base import BaseAgent
from src.models.schemas import Query, AgentResponse, Context

logger = logging.getLogger(__name__)

DEFAULT_ANSWER_MODEL = "mistralai/mistral-large-4-1t-a52b"
DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_PROVIDER = "nvidia"

SYSTEM_PROMPT = (
    "You are a precise RAG answering agent. Answer the user's question using "
    "ONLY the context documents provided in the user message. If the answer is "
    "not present in the context, say that you could not find the information in "
    "the provided documents. Always respond in Persian/Farsi."
)

# Persian: "Unfortunately I could not generate an answer. Please ask your question again."
EMPTY_ANSWER_FALLBACK = (
    "\u0645\u062a\u0627\u0633\u0641\u0627\u0646\u0647 "
    "\u0646\u062a\u0648\u0627\u0646\u0633\u062a\u0645 "
    "\u067e\u0627\u0633\u062e\u06cc "
    "\u062a\u0648\u0644\u06cc\u062f "
    "\u06a9\u0646\u0645. "
    "\u0644\u0637\u0641\u0627\u064b "
    "\u0633\u0648\u0627\u0644 "
    "\u062e\u0648\u062f "
    "\u0631\u0627 "
    "\u062f\u0648\u0628\u0627\u0631\u0647 "
    "\u0645\u0637\u0631\u062d "
    "\u06a9\u0646\u06cc\u062f."
)


class NVIDIAAnswerAgent(BaseAgent):
    """
    Answer Agent using the NVIDIA cloud LLM (mistralai/mistral-large-4-1t-a52b).

    - No local model downloads; inference happens on the NVIDIA API.
    - The chat call runs in a worker thread (asyncio.to_thread) so the
      FastAPI event loop is never blocked.
    - reasoning_effort is forwarded to the model (default: "high").
    """

    def __init__(
        self,
        name: str,
        model_name: str = DEFAULT_ANSWER_MODEL,
        provider: str = DEFAULT_PROVIDER,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        temperature: float = 0.5,
        max_tokens: int = 4096,
        top_p: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        reasoning_effort: str = "high",
        timeout: float = 120.0,
    ):
        """
        Args:
            name: Agent name.
            model_name: NVIDIA chat model ID (default: mistralai/mistral-large-4-1t-a52b).
            provider: Label reported in metadata (default: "nvidia").
            api_key: NVIDIA API key. Falls back to the NVIDIA_LLM_API_KEY env var.
            base_url: NVIDIA OpenAI-compatible endpoint.
            temperature: Sampling temperature (0.0 - 1.0).
            max_tokens: Maximum tokens to generate.
            top_p: Nucleus sampling parameter.
            frequency_penalty / presence_penalty: Frequency/presence penalties.
            reasoning_effort: Reasoning effort hint ("low" / "medium" / "high").
            timeout: Per-request timeout in seconds (reasoning can be slow).
        """
        super().__init__(name)

        self.model_name = model_name
        self.provider = provider
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.frequency_penalty = frequency_penalty
        self.presence_penalty = presence_penalty
        self.reasoning_effort = reasoning_effort
        self.timeout = timeout

        # Resolve the API key: explicit arg -> NVIDIA_LLM_API_KEY env var
        self.api_key = api_key or os.getenv("NVIDIA_LLM_API_KEY")
        if not self.api_key:
            raise ValueError(
                "NVIDIAAnswerAgent requires an NVIDIA API key. "
                "Set NVIDIA_LLM_API_KEY in your .env file or environment."
            )
        self.base_url = base_url

        # OpenAI-compatible client pointed at the NVIDIA endpoint
        self._client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=timeout,
            max_retries=0,  # deterministic timing: failures surface immediately
        )
        logger.info(
            "NVIDIAAnswerAgent: client ready (model=%s, base_url=%s, reasoning_effort=%s).",
            self.model_name,
            self.base_url,
            self.reasoning_effort,
        )

    # ------------------------------------------------------------------
    # Prompting
    # ------------------------------------------------------------------
    def _build_messages(self, context_text: str, query_text: str) -> list:
        """Build the chat messages: system rules + context/question user turn."""
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Context:\n{context_text or 'No context available.'}\n\n"
                    f"User Question: {query_text}\n\n"
                    "Answer the question based ONLY on the context above. "
                    "If the answer is not in the context, say you could not find "
                    "this information in the provided documents."
                ),
            },
        ]

    def _generate(self, context_text: str, query_text: str) -> str:
        """Synchronous chat completion call (runs inside a worker thread)."""
        response = self._client.chat.completions.create(
            model=self.model_name,
            messages=self._build_messages(context_text, query_text),
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            frequency_penalty=self.frequency_penalty,
            presence_penalty=self.presence_penalty,
            extra_body={"reasoning_effort": self.reasoning_effort},
        )
        message = response.choices[0].message
        # Reasoning models may return content=None when only thinking tokens
        # were produced - treat that as an empty answer.
        return (message.content or "").strip()

    # ------------------------------------------------------------------
    # BaseAgent interface
    # ------------------------------------------------------------------
    async def process(
        self,
        query: Query,
        shared_context: Optional[Dict[str, Any]] = None,
    ) -> AgentResponse:
        """Generate the final answer with the NVIDIA cloud model."""
        try:
            context_data = (shared_context or {}).get("final_context")
            if context_data:
                context = Context(**context_data)
            else:
                context = Context(documents=[], combined_text="")

            logger.info("NVIDIAAnswerAgent: generating answer for: %s...", query.text[:50])
            # Network call -> worker thread so the event loop is not blocked.
            response_text = await asyncio.wait_for(
                asyncio.to_thread(
                    self._generate,
                    context.combined_text,
                    query.text,
                ),
                timeout=self.timeout + 30,
            )

            if not response_text:
                response_text = EMPTY_ANSWER_FALLBACK

            logger.info("NVIDIAAnswerAgent: generated %s characters.", len(response_text))

            return AgentResponse(
                agent_name=self.name,
                success=True,
                data=response_text,
                metadata={
                    "source": "nvidia_mistral",
                    "model": self.model_name,
                    "response_length": len(response_text),
                    "mode": "cloud_llm",
                },
            )

        except Exception as e:
            logger.exception("NVIDIAAnswerAgent crashed: %s", str(e))
            return AgentResponse(
                agent_name=self.name,
                success=False,
                error=f"NVIDIA answer model failed: {str(e)}",
            )

    async def stream(
        self,
        query: Query,
        shared_context: Optional[Dict[str, Any]] = None,
    ) -> AsyncGenerator[str, None]:
        """Stream the response in ~10-char chunks (generated first, then sliced)."""
        response = await self.process(query, shared_context)
        if response.success and response.data:
            text = response.data
            for i in range(0, len(text), 10):
                yield text[i : i + 10]
        else:
            yield f"\n\nError: {response.error if response.error else 'Unknown error'}"