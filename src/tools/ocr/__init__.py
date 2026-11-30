"""
OCR package - text extraction from images / scanned documents.

Shared by file-processing tools (first user: src/tools/ats). The NVIDIA
vision client lives in nvidia_ocr.py and is fully env-configurable
(OCR_* variables in .env).
"""

from src.tools.ocr.nvidia_ocr import NvidiaOCR, ocr_enabled

__all__ = ["NvidiaOCR", "ocr_enabled"]
