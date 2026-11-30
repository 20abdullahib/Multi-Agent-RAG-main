"""
NVIDIA vision OCR - converts images / scanned PDF pages into plain text.

Uses the NVIDIA cloud chat-completions endpoint (integrate.api.nvidia.com)
with a vision model (default: nvidia/nemotron-3-nano-omni-30b-a3b-reasoning),
exactly like the NVIDIA build.nvidia.com snippet - but every parameter is
env-configurable so it can be edited later without touching code:

    OCR_ENABLED           master switch (default true)
    OCR_BASE_URL          default https://integrate.api.nvidia.com/v1
    OCR_API_KEY           falls back to NVIDIA_LLM_API_KEY when empty
    OCR_MODEL             vision model id
    OCR_MAX_TOKENS        response token budget    (default 65536)
    OCR_REASONING_BUDGET  thinking-token budget    (default 16384)
    OCR_TEMPERATURE       sampling temperature     (default 0.6)
    OCR_TOP_P             nucleus sampling         (default 0.95)
    OCR_TIMEOUT           request timeout seconds  (default 180)

Images are sent inline as base64 data URIs (privacy-safe: the file is read
from our own storage and encoded locally) or via a public URL.
"""

import base64
import logging
import os
import re
from typing import Optional

import requests

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"

OCR_PROMPT = (
    "Extract ALL text from this document image, preserving the reading order. "
    "Include headings, contact details, section titles, bullet points, dates "
    "and table content as plain lines. Output ONLY the extracted text - no "
    "commentary, no markdown formatting, no explanations."
)

# Nemotron reasoning models may emit think-traces inside the answer - strip.
_THINK_RE = re.compile("<think" + ">.*?" + "</think" + ">",
                       re.DOTALL | re.IGNORECASE)


def ocr_enabled() -> bool:
    """Master switch from the environment (OCR_ENABLED, default true)."""
    return os.getenv("OCR_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")

class NvidiaOCR:
    """Thin client for the NVIDIA vision chat-completions endpoint."""

    def __init__(self, api_key: Optional[str] = None,
                 base_url: Optional[str] = None,
                 model: Optional[str] = None):
        self.api_key = (api_key or os.getenv("OCR_API_KEY")
                        or os.getenv("NVIDIA_LLM_API_KEY") or "")
        self.base_url = (base_url or os.getenv("OCR_BASE_URL")
                         or DEFAULT_BASE_URL).rstrip("/")
        self.model = model or os.getenv("OCR_MODEL") or DEFAULT_MODEL
        self.timeout = float(os.getenv("OCR_TIMEOUT", "180"))
        self.available = ocr_enabled() and bool(self.api_key)
        if not self.available:
            logger.warning("NvidiaOCR: disabled or missing API key "
                           "(OCR_ENABLED=%s, key present=%s).",
                           ocr_enabled(), bool(self.api_key))

    @staticmethod
    def to_data_uri(data: bytes, mime: Optional[str] = None) -> str:
        """Inline image as a base64 data URI (no public URL needed)."""
        mime = mime or "image/png"
        return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")

    def image_to_text(self, image_data: Optional[bytes] = None,
                      image_url: Optional[str] = None,
                      mime: Optional[str] = None,
                      prompt: str = OCR_PROMPT) -> str:
        """
        OCR one image. Provide either raw bytes (encoded to a data URI) or a
        reachable image URL. Returns the extracted plain text; raises
        RuntimeError on transport/API errors so callers can react.
        """
        if not self.available:
            raise RuntimeError(
                "OCR is disabled or NVIDIA_API_KEY/OCR_API_KEY is missing.")
        if not image_data and not image_url:
            raise ValueError("image_to_text needs image_data or image_url.")

        source = image_url or self.to_data_uri(image_data, mime)
        body = {
            "model": self.model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": source}},
                ],
            }],
            "max_tokens": int(os.getenv("OCR_MAX_TOKENS", "65536")),
            "temperature": float(os.getenv("OCR_TEMPERATURE", "0.6")),
            "top_p": float(os.getenv("OCR_TOP_P", "0.95")),
            "stream": False,
            # Non-standard NVIDIA fields go at the top level of the JSON body
            # (same shape as the build.nvidia.com python snippet).
            "reasoning_budget": int(os.getenv("OCR_REASONING_BUDGET", "16384")),
        }
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "application/json",
                "Connection": "close",
            },
            json=body,
            timeout=self.timeout,
        )
        response.raise_for_status()
        text = self._content_text(response.json())
        if not text:
            raise RuntimeError("OCR returned an empty response.")
        return text

    @staticmethod
    def _content_text(data: dict) -> str:
        """Pull the assistant text out of a chat-completions response."""
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            return ""
        content = message.get("content")
        if isinstance(content, list):
            # Some vision models answer with content parts.
            parts = [part.get("text", "") for part in content
                     if isinstance(part, dict)]
            content = "\n".join(p for p in parts if p)
        text = str(content or "")
        text = _THINK_RE.sub("", text)          # drop reasoning traces
        return text.strip()
