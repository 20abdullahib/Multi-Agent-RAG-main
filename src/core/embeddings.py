"""
Cloud-based embedding generation via the HuggingFace Inference API.

Replaces the previous local embedding stack (BAAI/bge-m3 via
sentence-transformers / langchain-huggingface).

Primary path : huggingface_hub.InferenceClient (provider: "hf-inference")
               client.feature_extraction(text, model="Qwen/Qwen3-Embedding-0.6B")
Fallback path: OpenAI-compatible embeddings endpoint on the HF router
               (https://router.huggingface.co/deepinfra/v1/openai/embeddings)

All returned vectors are L2-normalized client-side so that
cosine similarity == dot product, matching the behavior of the previous
normalized BGE-M3 embeddings (score = 1 - distance, dedup threshold 0.85).
"""

import os
import time
import logging
from typing import List, Optional

import numpy as np
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
DEFAULT_PROVIDER = "hf-inference"
DEFAULT_ROUTER_URL = "https://router.huggingface.co/deepinfra/v1/openai/embeddings"


class HFInferenceEmbeddings(Embeddings):
    """
    LangChain-compatible embeddings backed by the HuggingFace Inference API.

    Notes:
    - `embed_query` / `embed_documents` are synchronous (network I/O).
      Inside async pipelines, call them from worker threads
      (`asyncio.to_thread`) like the Retriever and Reasoner agents do.
    - Requires an API key: pass `api_key` or set the `HF_TOKEN`
      (or `HUGGINGFACEHUB_API_TOKEN`) environment variable.
    - Vectors are L2-normalized before being returned.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        provider: str = DEFAULT_PROVIDER,
        api_key: Optional[str] = None,
        router_url: str = DEFAULT_ROUTER_URL,
        batch_size: int = 16,
        max_retries: int = 3,
        retry_backoff_seconds: float = 1.5,
        timeout: float = 30.0,
    ):
        """
        Args:
            model_name: Cloud embedding model ID (default: Qwen/Qwen3-Embedding-0.6B).
            provider: HuggingFace Inference provider (default: "hf-inference").
            api_key: HuggingFace token. Falls back to HF_TOKEN env var.
            router_url: OpenAI-compatible embeddings endpoint used as fallback.
            batch_size: Number of texts per embed_documents request.
            max_retries: Retry attempts per batch before raising.
            retry_backoff_seconds: Base backoff (exponential: 1x, 2x, 4x, ...).
            timeout: Per-request timeout in seconds.
        """
        self.model_name = model_name
        self.provider = provider
        self.router_url = router_url
        self.batch_size = max(1, batch_size)
        self.max_retries = max(1, max_retries)
        self.retry_backoff_seconds = retry_backoff_seconds
        self.timeout = timeout

        # Resolve the API key: explicit arg -> HF_TOKEN -> HUGGINGFACEHUB_API_TOKEN
        self.api_key = (
            api_key
            or os.getenv("HF_TOKEN")
            or os.getenv("HUGGINGFACEHUB_API_TOKEN")
        )
        if not self.api_key:
            raise ValueError(
                "HFInferenceEmbeddings requires a HuggingFace API key. "
                "Set HF_TOKEN in your .env file or environment."
            )

        # Primary client (huggingface_hub InferenceClient)
        self._client = None
        try:
            from huggingface_hub import InferenceClient

            self._client = InferenceClient(
                provider=self.provider,
                api_key=self.api_key,
                timeout=self.timeout,
            )
            logger.info(
                "HFInferenceEmbeddings: InferenceClient ready (model=%s, provider=%s).",
                self.model_name,
                self.provider,
            )
        except Exception as e:
            # InferenceClient unavailable -> the requests-based fallback will be used
            logger.warning(
                "HFInferenceEmbeddings: InferenceClient unavailable (%s). "
                "Will use the requests fallback endpoint.",
                e,
            )
            self._client = None

    # ------------------------------------------------------------------
    # LangChain Embeddings interface
    # ------------------------------------------------------------------
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query text; returns an L2-normalized vector."""
        return self._embed_batch([text])[0]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of texts in batches; returns L2-normalized vectors."""
        if not texts:
            return []
        vectors: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            chunk = [t if isinstance(t, str) else str(t) for t in texts[i : i + self.batch_size]]
            vectors.extend(self._embed_batch(chunk))
        return vectors

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed one batch with retries; switches to the fallback endpoint
        permanently if the InferenceClient path fails."""
        last_error: Optional[Exception] = None

        for attempt in range(1, self.max_retries + 1):
            # ----- Primary path: InferenceClient (feature_extraction) -----
            if self._client is not None:
                try:
                    result = self._client.feature_extraction(texts, model=self.model_name)
                    return self._normalize(result)
                except Exception as client_err:
                    logger.warning(
                        "HFInferenceEmbeddings: InferenceClient call failed (%s). "
                        "Switching to the requests fallback endpoint.",
                        client_err,
                    )
                    self._client = None  # permanent switch to fallback

            # ----- Fallback path: OpenAI-compatible embeddings endpoint -----
            try:
                return self._embed_batch_requests(texts)
            except Exception as e:
                last_error = e
                wait = self.retry_backoff_seconds * (2 ** (attempt - 1))
                logger.warning(
                    "HFInferenceEmbeddings: embedding request failed "
                    "(attempt %s/%s): %s. Retrying in %.1fs...",
                    attempt,
                    self.max_retries,
                    e,
                    wait,
                )
                time.sleep(wait)

        raise RuntimeError(
            f"Embedding failed after {self.max_retries} attempts: {last_error}"
        )

    def _embed_batch_requests(self, texts: List[str]) -> List[List[float]]:
        """Call the OpenAI-compatible embeddings endpoint on the HF router.

        Request : {"model": <id>, "input": ["...", ...]}
        Response: {"data": [{"index": 0, "embedding": [...]}, ...]}
        """
        import requests

        response = requests.post(
            self.router_url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model_name, "input": texts},
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()

        data = payload.get("data", [])
        if len(data) != len(texts):
            raise RuntimeError(
                f"Unexpected embeddings response size: got {len(data)}, "
                f"expected {len(texts)}"
            )

        ordered = sorted(data, key=lambda item: item.get("index", 0))
        return self._normalize([item["embedding"] for item in ordered])

    def _normalize(self, embeddings) -> List[List[float]]:
        """L2-normalize 1-D or 2-D arrays and return lists of floats."""
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        if arr.ndim != 2:
            raise RuntimeError(f"Unexpected embedding shape: {arr.shape}")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        arr = arr / norms
        return arr.astype(np.float32).tolist()