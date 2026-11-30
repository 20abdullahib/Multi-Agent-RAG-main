"""
Resume/file text extraction for the tools layer.

Strategy (fast path first, OCR only when needed):
  - PDF  : PyMuPDF (fitz) text layer -> if too few chars (scanned PDF),
           render pages to PNG and OCR them with the NVIDIA vision model.
  - DOCX : python-docx (paragraphs + tables) - no OCR needed.
  - TXT/MD: direct decode.
  - Images (png/jpg/webp/...): NVIDIA OCR directly.
  - Legacy .doc: attempted as docx; otherwise a friendly error.

OCR model + limits come from the env (OCR_* - see src/tools/ocr/nvidia_ocr).
"""

import logging
import mimetypes
import os
from typing import Any, Dict, Optional

from src.tools.ocr.nvidia_ocr import OCR_PROMPT, NvidiaOCR, ocr_enabled

logger = logging.getLogger(__name__)

IMAGE_EXTS = {"png", "jpg", "jpeg", "webp", "bmp", "gif", "tif", "tiff"}


class UnsupportedFileError(RuntimeError):
    """The file type cannot be parsed by any available extractor."""


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


class ResumeParser:
    """Extracts plain text from uploaded files (OCR fallback included)."""

    def __init__(self, ocr: Optional[NvidiaOCR] = None):
        self.ocr = ocr or NvidiaOCR()
        self.min_text_chars = _env_int("OCR_MIN_TEXT_CHARS", 200)
        self.max_ocr_pages = _env_int("OCR_MAX_PAGES", 6)

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------
    def extract(self, filename: str, data: bytes,
                mime: Optional[str] = None) -> Dict[str, Any]:
        """
        Returns:
            {"text": str, "ocr_used": bool, "pages": int|None, "source": str}
        source: "text" (built-in parser) | "ocr" (vision model) | "direct".
        """
        ext = (filename.rsplit(".", 1)[-1].lower()
               if "." in (filename or "") else "")
        mime = mime or mimetypes.guess_type(filename or "")[0]

        if ext in IMAGE_EXTS or (mime or "").startswith("image/"):
            return self._extract_image(data, mime)
        if ext == "pdf" or mime == "application/pdf":
            return self._extract_pdf(data)
        if ext == "docx" or (mime or "").endswith(
                "wordprocessingml.document"):
            return self._extract_docx(data)
        if ext in ("txt", "md", "markdown", "text", "csv", "json"):
            return {"text": data.decode("utf-8", errors="replace"),
                    "ocr_used": False, "pages": None, "source": "direct"}
        if ext == "doc" or mime == "application/msword":
            # Legacy Word: python-docx sometimes opens RTF-like .doc - try it,
            # else tell the user to re-save as .docx / PDF.
            try:
                return self._extract_docx(data)
            except Exception:
                raise UnsupportedFileError(
                    "Legacy .doc files are not supported - please save the "
                    "document as .docx or PDF and attach it again.")
        # Unknown type: last resort, try plain-text decode.
        text = data.decode("utf-8", errors="replace")
        if len(text.strip()) >= 40:
            return {"text": text, "ocr_used": False, "pages": None,
                    "source": "direct"}
        raise UnsupportedFileError(
            f"Unsupported file type: '{ext or mime or 'unknown'}' - attach a "
            "PDF, DOCX, TXT or image file.")

    # ------------------------------------------------------------------
    # Per-format extractors
    # ------------------------------------------------------------------
    def _extract_pdf(self, data: bytes) -> Dict[str, Any]:
        try:
            import fitz  # PyMuPDF
        except ImportError as e:  # pragma: no cover - dependency guard
            raise UnsupportedFileError(
                "PDF support requires the PyMuPDF package (pip install PyMuPDF).") from e

        doc = fitz.open(stream=data, filetype="pdf")
        try:
            text = "\n".join(page.get_text("text") for page in doc)
            pages = doc.page_count
            if len(text.strip()) >= self.min_text_chars:
                return {"text": text, "ocr_used": False, "pages": pages,
                        "source": "text"}

            # Scanned / image-only PDF: render pages and OCR them.
            logger.info("ResumeParser: PDF text layer too short (%s chars) - "
                        "OCR up to %s page(s).", len(text.strip()),
                        self.max_ocr_pages)
            if not (ocr_enabled() and self.ocr.available):
                logger.warning("ResumeParser: OCR unavailable - returning the "
                               "partial text layer only.")
                return {"text": text, "ocr_used": False, "pages": pages,
                        "source": "text"}
            chunks = []
            for index, page in enumerate(doc):
                if index >= self.max_ocr_pages:
                    break
                pix = page.get_pixmap(matrix=fitz.Matrix(2.2, 2.2))  # ~160 DPI
                page_text = self.ocr.image_to_text(
                    image_data=pix.tobytes("png"), mime="image/png",
                    prompt=OCR_PROMPT)
                if page_text:
                    chunks.append(page_text)
            ocr_text = "\n\n".join(chunks).strip()
            if len(ocr_text) > len(text.strip()):
                return {"text": ocr_text, "ocr_used": True, "pages": pages,
                        "source": "ocr"}
            return {"text": text or ocr_text, "ocr_used": bool(chunks),
                    "pages": pages, "source": "text"}
        finally:
            doc.close()

    def _extract_docx(self, data: bytes) -> Dict[str, Any]:
        try:
            import io

            from docx import Document
        except ImportError as e:  # pragma: no cover - dependency guard
            raise UnsupportedFileError(
                "DOCX support requires python-docx (pip install python-docx).") from e
        document = Document(io.BytesIO(data))
        parts = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells]
                if any(cells):
                    parts.append(" | ".join(cells))
        text = "\n".join(parts)
        if not text.strip():
            raise UnsupportedFileError(
                "The DOCX file contains no readable text.")
        return {"text": text, "ocr_used": False, "pages": None,
                "source": "text"}

    def _extract_image(self, data: bytes, mime: Optional[str]) -> Dict[str, Any]:
        if not (ocr_enabled() and self.ocr.available):
            raise UnsupportedFileError(
                "Image files need OCR, but OCR is disabled or no NVIDIA API "
                "key is configured (OCR_ENABLED / OCR_API_KEY).")
        text = self.ocr.image_to_text(image_data=data, mime=mime)
        return {"text": text, "ocr_used": True, "pages": 1, "source": "ocr"}