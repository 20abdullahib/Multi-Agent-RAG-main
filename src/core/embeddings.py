"""
Cloud-based embedding generation via the NVIDIA API (OpenAI-compatible).

Replaces the previous local embedding stack (BAAI/bge-m3) and the earlier
HuggingFace Inference implementation. No HuggingFace dependencies are used.

Endpoint : https://integrate.api.nvidia.com/v1 (OpenAI-compatible)
Model    : nvidia/nemotron-3.5-embed-8b
Auth     : NVIDIA_API_KEY environment variable (or explicit api_key)

Call shape:
    client.embeddings.create(
        input=["..."],
        model="nvidia/nemotron-3.5-embed-8b",
        encoding_format="float",
        extra_body={"modality": ["text"], "input_type": "query", "truncate": "END"},
    )

Notes:
- `embed_query` uses input_type="query" (for search queries).
- `embed_documents` uses input_type="passage" (for documents/passages).
- All returned vectors are L2-normalized client-side so that
  cosine similarity == dot product.
"""

import os
import time
import logging
from typing import List, Optional

import numpy as np
from langchain_core.embeddings import Embeddings
from openai import OpenAI

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-8b"
DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_PROVIDER = "nvidia"


class NVIDIAEmbeddings(Embeddings):
    """
    LangChain-compatible embeddings backed by the NVIDIA API
    (OpenAI-compatible embeddings endpoint).

    Notes:
    - `embed_query` / `embed_documents` are synchronous (network I/O).
      Inside async pipelines, call them from worker threads
      (`asyncio.to_thread`) like the Retriever and Reasoner agents do.
    - Requires an API key: pass `api_key` or set the `NVIDIA_API_KEY`
      environment variable.
    - Vectors are L2-normalized before being returned.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        provider: str = DEFAULT_PROVIDER,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        max_retries: int = 3,
        retry_backoff_seconds: float = 1.5,
        timeout: float = 30.0,
        truncate: str = "END",
        query_input_type: str = "query",
        passage_input_type: str = "passage",
    ):
        """
        Args:
            model_name: NVIDIA embedding model ID (default: nvidia/nemotron-3.5-embed-8b).
            provider: Label reported in metadata/API responses (default: "nvidia").
            api_key: NVIDIA API key. Falls back to the NVIDIA_API_KEY env var.
            base_url: NVIDIA OpenAI-compatible endpoint.
            max_retries: Retry attempts per batch before raising.
            retry_backoff_seconds: Base backoff (exponential: 1x, 2x, 4x, ...).
            timeout: Per-request timeout in seconds.
            truncate: How to handle inputs above the model context ("END" or "NONE").
            query_input_type: extra_body input_type used by embed_query.
            passage_input_type: extra_body input_type used by embed_documents.
        """
        self.model_name = model_name
        self.provider = provider
        self.base_url = base_url
        self.max_retries = max(1, max_retries)
        self.retry_backoff_seconds = retry_backoff_seconds
        self.timeout = timeout
        self.truncate = truncate
        self.query_input_type = query_input_type
        self.passage_input_type = passage_input_type

        # Resolve the API key: explicit arg -> NVIDIA_API_KEY env var
        self.api_key = api_key or os.getenv("NVIDIA_API_KEY")
        if not self.api_key:
            raise ValueError(
                "NVIDIAEmbeddings requires an NVIDIA API key. "
                "Set NVIDIA_API_KEY in your .env file or environment."
            )

        # OpenAI-compatible client pointed at the NVIDIA endpoint
        self._client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout,
        )
        logger.info(
            "NVIDIAEmbeddings: client ready (model=%s, base_url=%s).",
            self.model_name,
            self.base_url,
        )

    # ------------------------------------------------------------------
    # LangChain Embeddings interface
    # ------------------------------------------------------------------
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query text (input_type="query"); L2-normalized."""
        return self._embed_batch([text], self.query_input_type)[0]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of texts (input_type="passage"); L2-normalized.

        Sends one request per text: the NVIDIA endpoint rejects multi-text
        batches with HTTP 422 (content-safety screening), so requests are
        issued sequentially per input.
        """
        if not texts:
            return []
        vectors: List[List[float]] = []
        for t in texts:
            vectors.extend(
                self._embed_batch([t if isinstance(t, str) else str(t)], self.passage_input_type)
            )
        return vectors

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _embed_batch(self, texts: List[str], input_type: str) -> List[List[float]]:
        """Embed one batch with retries and exponential backoff."""
        last_error: Optional[Exception] = None

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self._client.embeddings.create(
                    input=texts,
                    model=self.model_name,
                    encoding_format="float",
                    extra_body={
                        "modality": ["text"],
                        "input_type": input_type,
                        "truncate": self.truncate,
                    },
                )
                # OpenAI-compatible shape: {"data": [{"index": 0, "embedding": [...]}, ...]}
                ordered = sorted(response.data, key=lambda item: getattr(item, "index", 0))
                return self._normalize([item.embedding for item in ordered])
            except Exception as e:
                last_error = e
                wait = self.retry_backoff_seconds * (2 ** (attempt - 1))
                logger.warning(
                    "NVIDIAEmbeddings: embedding request failed "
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