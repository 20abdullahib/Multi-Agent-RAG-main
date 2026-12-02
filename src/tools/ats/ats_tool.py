"""
ATS tool - the first tool registered with the Router Agent (name: "ats").

Modes (auto-detected, see src/tools/registry.py for the full doc):
  extract : a file is attached -> download from Supabase Storage, extract
            the text (text layer first, NVIDIA OCR for scans/images), then
              - CV / resume -> LLM structured extraction (name, contact,
                skills, experience, education, certifications, links)
                -> file_extractions table + long-term user memory
              - any other document -> LLM summary -> file_extractions table
  score   : a job description is pasted -> deterministic, explainable ATS
            score of the latest extracted resume (ats_scorer.py):
            skills match, experience/degree knockouts, decision, gaps, tips.

Chat integration:
  - POST /v1/chat/message auto-calls auto_extract_for_attachment() when a
    file is attached, so the profile exists before the AI answers.
  - The Router Agent routes "score my CV against this JD..." prompts here
    via SmartAsk._answer_tools -> run_ats_tool(prompt, filters, attachment).
"""

import json
import logging
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional

from openai import OpenAI

from src.tools.ats.ats_scorer import parse_job_description, score_resume
from src.tools.ats.resume_parser import ResumeParser, UnsupportedFileError
from src.tools.ats.store import ExtractionStore

logger = logging.getLogger(__name__)

EXTRACT_MODEL = os.getenv("ATS_EXTRACT_MODEL", "") or os.getenv("ANSWER_MODEL",
                                                                "mistralai/mistral-large-4-1t-a52b")

# ---------------------------------------------------------------------------
# LLM client + prompts (structured extraction / summarization)
# ---------------------------------------------------------------------------
_llm_lock = threading.Lock()
_llm_client: Optional[OpenAI] = None


def _llm() -> Optional[OpenAI]:
    """Shared OpenAI client pointed at the NVIDIA endpoint (lazy singleton)."""
    global _llm_client
    if _llm_client is not None:
        return _llm_client
    with _llm_lock:
        if _llm_client is None:
            api_key = os.getenv("NVIDIA_LLM_API_KEY")
            if not api_key:
                return None
            try:
                _llm_client = OpenAI(
                    api_key=api_key,
                    base_url=os.getenv("NVIDIA_BASE_URL",
                                       "https://integrate.api.nvidia.com/v1"),
                    timeout=90.0,
                    max_retries=1,
                )
            except Exception as e:
                logger.warning("ATS tool: LLM client init failed: %s", e)
                return None
    return _llm_client


PROFILE_SCHEMA_PROMPT = (
    "You are a precise CV/resume parser. From the resume text below, extract the "
    "candidate profile. Respond with ONLY a JSON object, no extra text, exactly "
    "this shape:\n"
    '{"full_name": "", "email": "", "phone": "", "location": "", '
    '"skills": [], "languages": [], '
    '"education": [{"degree": "", "institution": "", "year": ""}], '
    '"certifications": [{"name": "", "issuer": "", "date": "", "url": ""}], '
    '"experience": [{"title": "", "company": "", "start": "", "end": "", '
    '"description": ""}], "total_years_experience": 0, '
    '"links": {"github": "", "linkedin": "", "portfolio": ""}, "summary": ""}\n'
    "Rules: skills and languages are lowercase strings; total_years_experience is "
    "a NUMBER estimated from the work history (0 if unclear); summary is two "
    "plain sentences describing the candidate; keep the resume's own language "
    "for values. certifications MUST list EVERY certificate, course or training "
    "found in the CV with its issuer, date and the URL when one is shown. "
    "links holds the candidate's own links (github, linkedin, portfolio). "
    "Use empty string / empty list when a field is not found."
)

SUMMARY_PROMPT = (
    "Summarize the document below for an assistant that must answer questions "
    "about it later. Reply with 3-5 concise bullet-style lines covering what the "
    "document is, its key facts, and anything actionable. Use the SAME language "
    "as the document.\n\nDocument:\n"
)

# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------
def _parse_json_object(raw: str) -> Optional[Dict[str, Any]]:
    match = re.search(r"\{.*\}", raw or "", re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def _extract_profile_llm(text: str, attempts: int = 3) -> Dict[str, Any]:
    """
    LLM structured extraction of a resume (JSON schema above).

    Retries a few times with a short backoff: a single transient failure
    (timeout, rate limit, truncated/missing JSON) must NOT be remembered as
    "this file has no profile" - that used to poison the cached extraction
    row permanently (structured={} + raw-text summary).
    """
    client = _llm()
    if client is None:
        return {}
    attempts = max(1, attempts)
    last_err: Any = None
    for attempt in range(1, attempts + 1):
        try:
            response = client.chat.completions.create(
                model=EXTRACT_MODEL,
                messages=[
                    {"role": "system", "content": PROFILE_SCHEMA_PROMPT},
                    {"role": "user", "content": text[:24000]},
                ],
                max_tokens=int(os.getenv("ATS_EXTRACT_MAX_TOKENS", "4000")),
                temperature=0.1,
                extra_body={"reasoning_effort": "low"},
            )
            raw = response.choices[0].message.content or ""
            profile = _parse_json_object(raw)
            if profile:
                return profile
            last_err = "no JSON in LLM output"
            logger.warning("ATS tool: profile extraction returned no JSON "
                           "(attempt %s/%s).", attempt, attempts)
        except Exception as e:
            last_err = e
            logger.warning("ATS tool: profile extraction LLM call failed "
                           "(attempt %s/%s): %s", attempt, attempts, e)
        if attempt < attempts:
            time.sleep(1.5 * attempt)  # small backoff before the next try
    logger.warning("ATS tool: profile extraction failed after %s attempt(s): %s",
                   attempts, last_err)
    return {}


def _summarize_llm(text: str) -> str:
    """LLM summary for ordinary (non-resume) documents."""
    client = _llm()
    if client is None:
        return ""
    try:
        response = client.chat.completions.create(
            model=EXTRACT_MODEL,
            messages=[
                {"role": "system", "content": SUMMARY_PROMPT + text[:24000]},
                {"role": "user", "content": "Summarize this document now."},
            ],
            max_tokens=int(os.getenv("ATS_SUMMARY_MAX_TOKENS", "500")),
            temperature=0.3,
            extra_body={"reasoning_effort": "low"},
        )
        return (response.choices[0].message.content or "").strip()
    except Exception as e:
        logger.warning("ATS tool: document summary LLM call failed: %s", e)
        return ""

# ---------------------------------------------------------------------------
# File handling
# ---------------------------------------------------------------------------
_parser_lock = threading.Lock()
_parser: Optional[ResumeParser] = None


def _get_parser() -> ResumeParser:
    global _parser
    with _parser_lock:
        if _parser is None:
            _parser = ResumeParser()
    return _parser


def _download_attachment(attachment: Dict[str, Any]):
    """Download the attached file's bytes from Supabase Storage."""
    from src.uploads.storage import UploadStorage

    storage_path = attachment.get("storage_path")
    if not storage_path:
        raise ValueError("Attachment record has no storage_path.")
    data = UploadStorage().download(storage_path)
    filename = attachment.get("filename") or "file"
    mime = attachment.get("mime_type")
    return filename, data, mime


def _is_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", text or ""))


def profile_context_note(profile: Dict[str, Any], filename: str = "") -> str:
    """
    Compact bracketed note describing an extracted CV profile, injected into
    the AI context on the attach turn AND on every follow-up turn (routes.py),
    so questions about the CV (skills, certificates, education) are answered
    from the stored extraction. Returns "" when nothing useful is known.
    """
    if not isinstance(profile, dict) or not profile:
        return ""
    bits: List[str] = []
    if profile.get("full_name"):
        bits.append(f"name: {profile['full_name']}")
    if profile.get("location"):
        bits.append(f"location: {profile['location']}")
    if profile.get("skills"):
        bits.append("skills: " + ", ".join(str(x) for x in profile["skills"][:14]))
    if profile.get("languages"):
        bits.append("languages: " + ", ".join(str(x) for x in profile["languages"][:8]))
    if profile.get("total_years_experience"):
        bits.append(f"~{profile['total_years_experience']} yrs experience")
    if profile.get("education"):
        edu_bits = []
        for e in profile["education"][:3]:
            if not isinstance(e, dict):
                continue
            degree = (e.get("degree") or "").strip()
            if not degree:
                continue
            inst = (e.get("institution") or "").strip()
            edu_bits.append(degree + (f" @ {inst}" if inst else ""))
        if edu_bits:
            bits.append("education: " + "; ".join(edu_bits))
    if profile.get("certifications"):
        cert_bits = []
        for c in profile["certifications"][:8]:
            if not isinstance(c, dict):
                continue
            name = (c.get("name") or "").strip()
            if not name:
                continue
            issuer = (c.get("issuer") or "").strip()
            url = (c.get("url") or "").strip()
            cert_bits.append(name + (f" ({issuer})" if issuer else "")
                             + (f" url: {url}" if url else ""))
        if cert_bits:
            bits.append("certifications: " + "; ".join(cert_bits))
    if not bits:
        return ""
    label = f"the user's CV “{filename}”" if filename else "the user's CV"
    return f"[{label}: " + "; ".join(bits) + "]"


def _profile_to_facts(profile: Dict[str, Any]) -> Dict[str, str]:
    """Flatten a structured CV profile into compact long-term memory facts."""
    facts: Dict[str, str] = {}
    if profile.get("full_name"):
        facts["full_name"] = str(profile["full_name"])
    if profile.get("location"):
        facts["location"] = str(profile["location"])
    if profile.get("email"):
        facts["email"] = str(profile["email"])
    if profile.get("skills"):
        facts["skills"] = ", ".join(str(s) for s in profile["skills"][:20])
    if profile.get("languages"):
        facts["languages"] = ", ".join(str(s) for s in profile["languages"][:10])
    if profile.get("total_years_experience"):
        facts["experience_years"] = str(profile["total_years_experience"])
    if profile.get("education"):
        edu_bits = []
        for e in profile["education"][:2]:
            if isinstance(e, dict) and (e.get("degree") or "").strip():
                inst = (e.get("institution") or "").strip()
                edu_bits.append(str(e["degree"]).strip()
                                + (f" @ {inst}" if inst else ""))
        if edu_bits:
            facts["education"] = "; ".join(edu_bits)
    if profile.get("certifications"):
        names = [(c.get("name") or "").strip()
                 for c in profile["certifications"][:8] if isinstance(c, dict)]
        names = [n for n in names if n]
        if names:
            facts["certifications"] = "; ".join(names)
    return facts


def _remember_profile_facts(profile: Dict[str, Any],
                            user_id: Optional[str]) -> None:
    """
    Persist CV profile facts into user_memory (long-term memory), best effort.

    Attaching a CV is the user's explicit "save this about me" act, so these
    profile facts OVERWRITE stale ones (e.g. an old wrong location). Facts the
    user states in chat afterwards still win: the background fact extractor
    runs on every exchange and upserts again.
    """
    facts = _profile_to_facts(profile or {})
    if not facts:
        return
    try:
        from src.memory.chat_store import ChatStore

        ChatStore().upsert_facts(facts, user_id)
        logger.info("ATS tool: %s CV fact(s) saved to long-term memory.", len(facts))
    except Exception as e:
        logger.warning("ATS tool: saving CV facts to memory failed: %s", e)


def _format_profile_answer(filename: str, profile: Dict[str, Any],
                           ocr_used: bool, arabic: bool,
                           intro: Optional[str] = None) -> str:
    """Human-readable extraction report for the chat reply."""
    if arabic:
        head = intro or f"تم استخراج المعلومات من الملف المرفق «{filename}»:"
        ocr_note = ("\n(تم استخدام OCR للنماذج الممسوحة ضوئياً.)" if ocr_used else "")
        lines = [head]
        if profile.get("full_name"):
            lines.append(f"• الاسم: {profile['full_name']}")
        contact = ", ".join(x for x in (profile.get("email"),
                                        profile.get("phone")) if x)
        if contact:
            lines.append(f"• التواصل: {contact}")
        if profile.get("skills"):
            lines.append("• المهارات: " + ", ".join(profile["skills"][:15]))
        if profile.get("total_years_experience"):
            lines.append(f"• سنوات الخبرة: ~{profile['total_years_experience']}")
        if profile.get("education"):
            edu = [e for e in profile["education"][:3] if isinstance(e, dict)]
            edu_line = "; ".join(
                (e.get("degree") or "") + ((" @ " + e["institution"]) if e.get("institution") else "")
                for e in edu if (e.get("degree") or "").strip())
            if edu_line:
                lines.append(f"• التعليم: {edu_line}")
        if profile.get("certifications"):
            cert_bits = []
            for c in profile["certifications"][:6]:
                if not isinstance(c, dict):
                    continue
                name = (c.get("name") or "").strip()
                if not name:
                    continue
                part = name
                if c.get("issuer"):
                    part += f" - {c['issuer']}"
                if c.get("date"):
                    part += f" ({c['date']})"
                if c.get("url"):
                    part += f" [{c['url']}]"
                cert_bits.append(part)
            if cert_bits:
                lines.append("• الشهادات: " + "; ".join(cert_bits))
        if isinstance(profile.get("links"), dict):
            links_line = ", ".join(f"{k}: {v}" for k, v in profile["links"].items() if v)
            if links_line:
                lines.append(f"• الروابط: {links_line}")
        if profile.get("summary"):
            lines.append(f"• ملخص: {profile['summary']}")
        return "\n".join(lines) + ocr_note
    head = intro or f"Extracted from the attached file “{filename}”:"
    ocr_note = ("\n(OCR was used to read the scanned pages.)" if ocr_used else "")
    lines = [head]
    if profile.get("full_name"):
        lines.append(f"• Name: {profile['full_name']}")
    contact = ", ".join(x for x in (profile.get("email"),
                                    profile.get("phone")) if x)
    if contact:
        lines.append(f"• Contact: {contact}")
    if profile.get("location"):
        lines.append(f"• Location: {profile['location']}")
    if profile.get("skills"):
        lines.append("• Skills: " + ", ".join(profile["skills"][:15]))
    if profile.get("languages"):
        lines.append("• Languages: " + ", ".join(profile["languages"][:10]))
    if profile.get("total_years_experience"):
        lines.append(f"• Experience: ~{profile['total_years_experience']} year(s)")
    if profile.get("education"):
        edu = profile["education"][:3]
        lines.append("• Education: " + "; ".join(
            (e.get("degree") or "") + ((" @ " + e["institution"]) if e.get("institution") else "")
            for e in edu if isinstance(e, dict)))
    if profile.get("certifications"):
        cert_bits = []
        for c in profile["certifications"][:6]:
            if not isinstance(c, dict):
                continue
            name = (c.get("name") or "").strip()
            if not name:
                continue
            part = name
            if c.get("issuer"):
                part += f" - {c['issuer']}"
            if c.get("date"):
                part += f" ({c['date']})"
            if c.get("url"):
                part += f" [{c['url']}]"
            cert_bits.append(part)
        if cert_bits:
            lines.append("• Certifications: " + "; ".join(cert_bits))
    if isinstance(profile.get("links"), dict):
        links_line = ", ".join(f"{k}: {v}" for k, v in profile["links"].items() if v)
        if links_line:
            lines.append(f"• Links: {links_line}")
    if profile.get("summary"):
        lines.append(f"• Summary: {profile['summary']}")
    return "\n".join(lines) + ocr_note

# ---------------------------------------------------------------------------
# Core extraction
# ---------------------------------------------------------------------------
def extract_attachment(attachment: Dict[str, Any], force: bool = False
                       ) -> Dict[str, Any]:
    """
    Download + parse one uploaded file and store the extraction.
    Returns the stored extraction row (or a minimal dict on store failure).
    Raises UnsupportedFileError for unparseable types.
    """
    store = ExtractionStore()
    file_id = attachment.get("id")
    user_id = attachment.get("user_id") or store.default_user_id

    if not force and file_id is not None:
        existing = store.get(file_id, user_id)
        if existing and (existing.get("structured") or existing.get("summary")):
            existing_structured = existing.get("structured") or {}
            if existing.get("kind") == "resume" and not existing_structured:
                # A previous extraction attempt FAILED (LLM returned no JSON):
                # the cached row only carries a raw-text summary. Never trust
                # it as the profile - fall through and re-extract (self-heal).
                logger.info("ATS tool: cached extraction for file %s has an "
                            "empty structured profile (previous failure) - "
                            "re-extracting.", file_id)
            elif (existing.get("kind") == "resume" and existing_structured
                    and "certifications" not in existing_structured):
                # Row predates the certifications/links schema - re-extract it
                # once so the stored profile is complete again.
                logger.info("ATS tool: cached extraction for file %s uses the "
                            "old schema (no certifications) - re-extracting.",
                            file_id)
            else:
                if existing.get("kind") == "resume" and existing_structured:
                    # Keep long-term memory in sync even on the cached path
                    # (cheap; only profile keys are written).
                    _remember_profile_facts(existing_structured, user_id)
                logger.info("ATS tool: cached extraction reused for file %s.",
                            file_id)
                return existing

    filename, data, mime = _download_attachment(attachment)
    parsed = _get_parser().extract(filename, data, mime)
    text = parsed["text"]
    kind = (attachment.get("kind") or "resume").lower()

    if kind == "resume":
        profile = _extract_profile_llm(text)
        summary = (profile.get("summary") or "").strip()
        structured = profile
        model_used = EXTRACT_MODEL
    else:
        profile = {}
        summary = _summarize_llm(text)
        structured = {}
        model_used = EXTRACT_MODEL

    row = store.upsert(
        file_id=file_id if file_id is not None else 0,
        user_id=user_id,
        kind=kind,
        filename=filename,
        text_chars=len(text),
        text_excerpt=text[:1200],
        structured=structured,
        summary=summary or text[:300],
        ocr_used=bool(parsed.get("ocr_used")),
        model=model_used,
    )
    if kind == "resume" and profile:
        # CV attached = the user's latest declaration of their details:
        # overwrite the profile facts in long-term memory.
        _remember_profile_facts(profile, user_id)
    result = row or {
        "file_id": file_id, "user_id": user_id, "kind": kind,
        "filename": filename, "structured": structured, "summary": summary,
        "ocr_used": bool(parsed.get("ocr_used")), "text_chars": len(text),
    }
    result.setdefault("source", parsed.get("source"))
    return result


def auto_extract_for_attachment(attachment: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Best-effort extraction for the chat attachment flow (routes.py).
    Returns {kind, summary, structured, ocr_used} or None on any failure -
    chat must never break because extraction failed.
    """
    try:
        result = extract_attachment(attachment, force=False)
        return {
            "kind": result.get("kind"),
            "summary": result.get("summary") or "",
            "structured": result.get("structured") or {},
            "ocr_used": bool(result.get("ocr_used")),
        }
    except UnsupportedFileError as e:
        logger.info("ATS auto-extract skipped: %s", e)
        return None
    except Exception as e:
        logger.warning("ATS auto-extract failed: %s", e)
        return None

# ---------------------------------------------------------------------------
# Tool entry point (registered as "ats" with the Router Agent)
# ---------------------------------------------------------------------------
_JD_HINTS = (
    "job description", "requirements", "qualifications", "responsibilities",
    "must have", "must-have", "about the role", "about you", "the role:",
    "we are looking for", "you will be responsible", "vacancy", "job posting",
    "score my resume", "ats score", "match my cv", "check my cv",
    "وظيفة", "المتطلبات", "الوصف الوظيفي", "قارن",
)


def _looks_like_jd(prompt: str) -> bool:
    low = (prompt or "").lower()
    if len(low) >= 350:
        return True
    return any(hint in low for hint in _JD_HINTS)


def _format_score_report(report: Dict[str, Any], filename: str,
                         arabic: bool) -> str:
    decision = report.get("decision", "Review")
    score = report.get("score", 0)
    if arabic:
        head = (f"نتيجة تقييم السيرة الذاتية «{filename}» مقابل الوصف الوظيفي: "
                f"**{decision}** (درجة التوافق {score}/100)")
        lines = [head]
        if report.get("matched_must_have"):
            lines.append("• مهارات مطلوبة متوفرة: " +
                         ", ".join(report["matched_must_have"][:12]))
        if report.get("missing_must_have"):
            lines.append("• مهارات مطلوبة ناقصة: " +
                         ", ".join(report["missing_must_have"][:12]))
        for k in report.get("knockouts") or []:
            state = "مستوفى" if k.get("ok") else "غير مستوفى"
            lines.append(f"• شرط أساسي ({k.get('rule')}): {state} - {k.get('detail')}")
        if report.get("tips"):
            lines.append("• نصائح: " + " ".join(report["tips"][:3]))
        return "\n".join(lines)
    head = (f"ATS evaluation of “{filename}” against the job description: "
            f"**{decision}** (match score {score}/100)")
    lines = [head]
    b = report.get("breakdown") or {}
    lines.append(f"• Breakdown: must-have {b.get('must_have_pct')}% · "
                 f"nice-to-have {b.get('nice_to_have_pct')}% · "
                 f"experience {b.get('experience_points')}/10 pts")
    if report.get("matched_must_have"):
        lines.append("• Matched must-have skills: " +
                     ", ".join(report["matched_must_have"][:12]))
    if report.get("missing_must_have"):
        lines.append("• Missing must-have skills: " +
                     ", ".join(report["missing_must_have"][:12]))
    for k in report.get("knockouts") or []:
        state = "PASS" if k.get("ok") else "FAIL"
        lines.append(f"• Knockout [{state}] {k.get('rule')} - {k.get('detail')}")
    if report.get("tips"):
        lines.append("• Tips: " + " ".join(report["tips"][:3]))
    return "\n".join(lines)

# ---------------------------------------------------------------------------
# QA from the stored profile (no-attachment follow-up turns)
# ---------------------------------------------------------------------------
_PROFILE_QA_WORDS = (
    # English section / fact words
    "skill", "language", "education", "degree", "university", "college",
    "experience", "work history", "certif", "certificate", "course",
    "training", "email", "phone", "contact", "location", "address",
    "github", "linkedin", "portfolio", "summary", "sections",
    # Arabic
    "مهارات", "لغات", "تعليم", "جامعة", "كلية", "خبرة", "خبرات", "شهاد",
    "دورات", "دورة", "بريد", "هاتف", "تواصل", "روابط", "سيرة",
)
_CV_WORDS = ("cv", "resume", "curriculum", "سيرة")


def _mentions_profile(prompt: str) -> bool:
    """Does the prompt talk about the user's CV/resume or one of its sections?"""
    low = (prompt or "").lower()
    return (any(w in low for w in _CV_WORDS)
            or any(w in low for w in _PROFILE_QA_WORDS))


def _answer_profile_question(prompt: str, stored: Dict[str, Any],
                             arabic: bool) -> str:
    """
    Deterministic answer about the stored CV profile for no-attachment turns
    that the router sent to the ATS tool. When the question is clearly about
    one section, answer with just that section; otherwise return the full
    profile ("give me all sections in the cv" -> everything).
    """
    profile = stored.get("structured") or {}
    fname = stored.get("filename") or "CV"
    low = (prompt or "").lower()

    def wants(*words: str) -> bool:
        return any(w in low for w in words)

    # ---- certifications ----
    if wants("certif", "certificate", "course", "training",
             "شهادات", "شهادة", "دورات", "دورة"):
        certs = [c for c in (profile.get("certifications") or [])
                 if isinstance(c, dict) and (c.get("name") or "").strip()]
        if arabic:
            lines = [f"الشهادات في سيرتك الذاتية «{fname}»:"]
            if not certs:
                lines.append("• لم يتم العثور على شهادات في السيرة المستخرجة.")
        else:
            lines = [f"Certifications in your CV “{fname}”:"]
            if not certs:
                lines.append("• No certifications were found in the extracted CV.")
        for c in certs:
            part = (c.get("name") or "").strip()
            if c.get("issuer"):
                part += f" - {c['issuer']}"
            if c.get("date"):
                part += f" ({c['date']})"
            if c.get("url"):
                part += f" [{c['url']}]"
            lines.append(f"• {part}")
        return "\n".join(lines)

    # ---- skills & languages ----
    if wants("skill", "language", "مهارات", "لغات"):
        skills = [str(s) for s in (profile.get("skills") or []) if str(s).strip()]
        langs = [str(x) for x in (profile.get("languages") or []) if str(x).strip()]
        if arabic:
            lines = [f"المهارات في سيرتك الذاتية «{fname}»:"]
            if skills:
                lines.append("• المهارات: " + ", ".join(skills[:25]))
            if langs:
                lines.append("• اللغات: " + ", ".join(langs[:10]))
            if not skills and not langs:
                lines.append("• لم يتم العثور على مهارات في السيرة المستخرجة.")
        else:
            lines = [f"Skills in your CV “{fname}”:"]
            if skills:
                lines.append("• Skills: " + ", ".join(skills[:25]))
            if langs:
                lines.append("• Languages: " + ", ".join(langs[:10]))
            if not skills and not langs:
                lines.append("• No skills were found in the extracted CV.")
        return "\n".join(lines)

    # ---- education ----
    if wants("education", "degree", "university", "college",
             "تعليم", "جامعة", "كلية"):
        edu = [e for e in (profile.get("education") or [])
               if isinstance(e, dict) and (e.get("degree") or "").strip()]
        if arabic:
            lines = [f"التعليم في سيرتك الذاتية «{fname}»:"]
            if not edu:
                lines.append("• لم يتم العثور على تعليم في السيرة المستخرجة.")
        else:
            lines = [f"Education in your CV “{fname}”:"]
            if not edu:
                lines.append("• No education entries were found in the extracted CV.")
        for e in edu:
            part = (e.get("degree") or "").strip()
            if e.get("institution"):
                part += f" @ {e['institution']}"
            if e.get("year"):
                part += f" ({e['year']})"
            lines.append(f"• {part}")
        return "\n".join(lines)

    # ---- experience ----
    if wants("experience", "work history", "خبرة", "خبرات", "عمل"):
        exp = [e for e in (profile.get("experience") or [])
               if isinstance(e, dict) and ((e.get("title") or "").strip()
                                           or (e.get("company") or "").strip())]
        if arabic:
            lines = [f"الخبرات في سيرتك الذاتية «{fname}»:"]
            if not exp:
                lines.append("• لم يتم العثور على خبرات في السيرة المستخرجة.")
        else:
            lines = [f"Experience in your CV “{fname}”:"]
            if not exp:
                lines.append("• No experience entries were found in the extracted CV.")
        for e in exp:
            part = (e.get("title") or "").strip()
            if e.get("company"):
                part += f" @ {e['company']}"
            period = " - ".join(x for x in ((e.get("start") or "").strip(),
                                            (e.get("end") or "").strip()) if x)
            if period:
                part += f" ({period})"
            lines.append(f"• {part}")
        if profile.get("total_years_experience"):
            if arabic:
                lines.append(f"• إجمالي الخبرة: ~{profile['total_years_experience']} سنة")
            else:
                lines.append(f"• Total: ~{profile['total_years_experience']} year(s)")
        return "\n".join(lines)

    # ---- contact & links ----
    if wants("email", "phone", "contact", "location", "address", "github",
             "linkedin", "portfolio", "تواصل", "بريد", "هاتف", "رقم", "روابط"):
        bits = []
        if profile.get("email"):
            bits.append(f"email: {profile['email']}")
        if profile.get("phone"):
            bits.append(f"phone: {profile['phone']}")
        if profile.get("location"):
            bits.append(f"location: {profile['location']}")
        if isinstance(profile.get("links"), dict):
            bits.extend(f"{k}: {v}" for k, v in profile["links"].items() if v)
        if arabic:
            lines = [f"بيانات التواصل من سيرتك الذاتية «{fname}»:"]
            lines.extend(f"• {b}" for b in bits)
            if not bits:
                lines.append("• لا توجد بيانات تواصل في السيرة المستخرجة.")
        else:
            lines = [f"Contact details from your CV “{fname}”:"]
            lines.extend(f"• {b}" for b in bits)
            if not bits:
                lines.append("• No contact details were found in the extracted CV.")
        return "\n".join(lines)

    # ---- default: everything ----
    if arabic:
        intro = f"إليك كل ما تم استخراجه من سيرتك الذاتية «{fname}»:"
    else:
        intro = f"Here's everything extracted from your CV “{fname}”:"
    return _format_profile_answer(fname, profile,
                                  bool(stored.get("ocr_used")), arabic,
                                  intro=intro)


def run_ats_tool(prompt: str, filters: Optional[Dict[str, Any]] = None,
                 attachment: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Router Agent entry point. Returns {"answer": str} (SmartAsk contract).
    """
    prompt = (prompt or "").strip()
    arabic = _is_arabic(prompt)
    filters = filters or {}

    try:
        # ---------------- SCORE mode ----------------
        if _looks_like_jd(prompt):
            store = ExtractionStore()
            user_id = attachment.get("user_id") if attachment else None
            extraction = (store.get(attachment.get("id"), user_id)
                          if attachment and attachment.get("id") is not None
                          else store.latest_resume())
            if not extraction or not extraction.get("structured"):
                no_profile = ("لم أجد سيرة ذاتية مستخرجة بعد - أرفق ملف CV في "
                              "المحادثة أولاً ثم اطلب التقييم." if arabic else
                              "I don't have an extracted resume yet - attach "
                              "your CV file in the chat first (or re-attach "
                              "it), then ask me to score it.")
                return {"answer": no_profile}
            jd = parse_job_description(prompt)
            report = score_resume(extraction["structured"], jd)
            answer = _format_score_report(report,
                                          extraction.get("filename") or "resume",
                                          arabic)
            # If a fresh file was attached with the JD, make sure it is stored.
            if attachment:
                try:
                    extract_attachment(attachment, force=False)
                except Exception as e:
                    logger.info("ATS: attachment extract during score failed: %s", e)
            return {"answer": answer}

        # ---------------- EXTRACT mode ----------------
        if attachment and attachment.get("id") is not None:
            result = extract_attachment(attachment, force=False)
            if result.get("kind") == "resume" and result.get("structured"):
                answer = _format_profile_answer(
                    result.get("filename") or "file", result["structured"],
                    bool(result.get("ocr_used")), arabic)
            else:
                summary = (result.get("summary") or "").strip()
                if summary:
                    answer = (f"قرأت الملف المرفق «{result.get('filename')}» وخلاصته:\n{summary}"
                              if arabic else
                              f"I read the attached file “{result.get('filename')}”. "
                              f"Summary:\n{summary}")
                else:
                    answer = ("تم حفظ محتوى الملف." if arabic else
                              "The file was processed and stored.")
            return {"answer": answer}

        # ---------------- QA from the stored profile ----------------
        # No attachment and no JD: if we already hold an extracted CV profile,
        # answer the question from it instead of printing the usage help.
        stored = ExtractionStore().latest_resume()
        if stored and stored.get("structured") and _mentions_profile(prompt):
            return {"answer": _answer_profile_question(prompt, stored, arabic)}

        # ---------------- Fallback: usage help ----------------
        help_en = (
            "I'm the ATS Resume Analyzer. Two things I can do:\n"
            "1. Attach your CV (PDF, DOCX or image) in the chat and I'll extract "
            "your information from it - name, contact details, skills, experience, "
            "education and certifications - and remember it for later answers.\n"
            "2. Paste a job description and ask \"score my resume against this "
            "job\" - I'll compare your CV with the requirements and give you a "
            "Shortlist / Review / Reject decision with the missing skills and "
            "improvement tips."
        )
        help_ar = (
            "أنا أداة تحليل السير الذاتية (ATS). أستطيع:\n"
            "1. إرفاق سيرتك الذاتية (PDF أو DOCX أو صورة) لأستخرج معلوماتك - "
            "الاسم، بيانات التواصل، المهارات، الخبرات والتعليم - وأحفظها.\n"
            "2. لصق وصف وظيفي وطلب \"قيّم سيرتي ضد هذه الوظيفة\" لأعطيك قرار "
            "القبول المبدئي مع المهارات الناقصة ونصائح التحسين."
        )
        return {"answer": help_ar if arabic else help_en}
    except UnsupportedFileError as e:
        return {"answer": str(e)}
    except Exception as e:
        logger.warning("ATS tool failed: %s", e)
        msg = ("تعذر تحليل الملف المرفق الآن - حاول مرة أخرى."
               if arabic else
               "Sorry - I couldn't analyze the attached file right now. "
               "Please try again.")
        return {"answer": msg}