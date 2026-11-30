"""
ATS tool package - the first registered assistant tool.

Files:
    ats_tool.py       tool entry point (extract / score modes) + auto-extract
    resume_parser.py  file download -> text (text layer, OCR fallback)
    ats_scorer.py     rule-based ATS scoring (skills, knockouts, decision)
    store.py          file_extractions table (Supabase) for parsed files
    router.py         REST endpoints: /v1/tools/ats/*
"""

from src.tools.ats.ats_tool import auto_extract_for_attachment, run_ats_tool

__all__ = ["run_ats_tool", "auto_extract_for_attachment"]
