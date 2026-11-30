"""
Rule-based ATS scoring - transparent recruiter-style screening logic.

Inspired by the ats-tracker-local project (rule-based, explainable,
no black-box scoring):

1. Parse the job description into must-have / nice-to-have qualifications,
   a minimum years-of-experience rule and an optional degree requirement.
2. Compare the extracted resume profile against those requirements.
3. Apply knockout rules (experience, degree) and compute a weighted match:
      must-have skills 70%  +  nice-to-have skills 20%  +  experience 10%
4. Produce a recruiter-style decision: Shortlist / Review / Reject,
   plus the missing skills (gaps) and candidate-mode improvement tips.

Everything is deterministic and explainable - every point in the report
says WHY it was awarded or deducted.
"""

import os
import re
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Job-description parsing
# ---------------------------------------------------------------------------
SECTION_MUST_RE = re.compile(
    r"\b(requirements|required qualifications|must have|must-have|"
    r"qualifications|skills required|what you.?ll bring|what you bring|"
    r"minimum qualifications)\b", re.IGNORECASE)
SECTION_NICE_RE = re.compile(
    r"\b(nice to have|nice-to-have|preferred qualifications|preferred skills|"
    r"bonus|plus(es)?|desirable|good to have)\b", re.IGNORECASE)
YEARS_RE = re.compile(r"(\d+)\s*\+?\s*(?:years?|yrs?)\b", re.IGNORECASE)
DEGREE_RE = re.compile(
    r"\b(bachelor(?:'?s?)?(?:\s+degree)?|b\.?s\.?c\.?|b\.?sc|"
    r"master(?:'?s?)?(?:\s+degree)?|m\.?s\.?c\.?|m\.?sc|ph\.?d|doctorate|"
    r"baccalaureate|diploma)\b", re.IGNORECASE)

DEGREE_CANON = {
    "phd": "phd", "doctorate": "phd", "ph.d": "phd",
    "master": "master", "masters": "master", "msc": "master", "m.sc": "master",
    "bachelor": "bachelor", "bachelors": "bachelor", "bsc": "bachelor",
    "b.sc": "bachelor", "baccalaureate": "bachelor", "diploma": "diploma",
}

# ---------------------------------------------------------------------------
# Skill lexicon (multi-word first - longest match wins)
# ---------------------------------------------------------------------------
SKILL_LEXICON = [
    # languages
    "php", "python", "javascript", "typescript", "java", "c++", "c#", "go",
    "rust", "kotlin", "swift", "ruby", "dart", "scala", "r", "matlab", "sql",
    "pl/sql", "bash", "powershell", "vba", "html", "css", "sass", "less",
    # frontend
    "laravel", "vue", "vue.js", "nuxt", "react", "react native", "next.js",
    "angular", "svelte", "jquery", "bootstrap", "tailwind", "tailwind css",
    "redux", "flutter", "android", "ios", "uikit", "jetpack compose",
    # backend / frameworks
    "django", "flask", "fastapi", "spring", "spring boot", "node.js", "nodejs",
    "express", "nestjs", "asp.net", ".net", "symfony", "codeigniter",
    "graphql", "rest api", "microservices", "websockets", "grpc",
    # data
    "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "keras",
    "nlp", "computer vision", "llm", "langchain", "rag", "opencv",
    "power bi", "tableau", "excel", "spark", "hadoop", "airflow", "etl",
    # databases
    "mysql", "postgresql", "postgres", "mongodb", "redis", "sqlite",
    "sql server", "oracle", "firebase", "supabase", "dynamodb", "elasticsearch",
    # devops / cloud
    "aws", "azure", "gcp", "google cloud", "docker", "kubernetes", "ci/cd",
    "jenkins", "github actions", "gitlab ci", "terraform", "ansible",
    "linux", "nginx", "apache", "git", "jira", "devops", "linux server admin",
    # qa / mobile / other
    "selenium", "cypress", "jest", "pytest", "unit testing", "automation testing",
    "wordpress", "woocommerce", "shopify", "magento", "drupal", "seo",
    "photoshop", "illustrator", "figma", "adobe xd", "canva", "autocad",
    "revit", "3ds max", "after effects", "premiere pro", "video editing",
    "content writing", "copywriting", "translation", "customer support",
    "telesales", "sales", "marketing", "digital marketing", "social media",
    "accounting", "bookkeeping", "quickbooks", "sap", "erp", "hr",
    "recruitment", "customer service", "data entry", "technical support",
    "network administration", "cybersecurity", "penetration testing",
    "machine learning", "deep learning", "data analysis", "data science",
    "project management", "agile", "scrum", "product management", "ui/ux",
    "user experience", "user interface", "wireframing", "prototyping",
]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _find_skills(text: str) -> List[str]:
    """All lexicon skills present in the text (longest phrase wins)."""
    low = f" {_norm(text)} "
    found: List[str] = []
    for skill in sorted(SKILL_LEXICON, key=len, reverse=True):
        pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
        if re.search(pattern, low):
            found.append(skill)
            # Avoid double-counting substrings (e.g. "vue" inside "vue.js").
            low = re.sub(pattern, " ", low)
    return found


def parse_job_description(jd_text: str) -> Dict[str, Any]:
    """
    Split a job description into structured requirements:
      must_have / nice_to_have skills, min_years, degree (canonical).
    """
    jd_text = jd_text or ""
    must_lines: List[str] = []
    nice_lines: List[str] = []
    other_lines: List[str] = []
    section = "other"
    for raw in jd_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if SECTION_MUST_RE.search(line) and len(line) < 80:
            section = "must"
            continue
        if SECTION_NICE_RE.search(line) and len(line) < 80:
            section = "nice"
            continue
        if section == "must":
            must_lines.append(line)
        elif section == "nice":
            nice_lines.append(line)
        else:
            other_lines.append(line)

    must_skills = _find_skills(" \n ".join(must_lines))
    nice_skills = _find_skills(" \n ".join(nice_lines))
    body_skills = _find_skills(" \n ".join(other_lines))
    if not must_skills:
        # No explicit "Requirements" section - treat the body skills as must.
        must_skills = body_skills
        body_skills = []

    years_matches = [int(m) for m in
                     YEARS_RE.findall(" ".join(must_lines + other_lines))]
    min_years = max(years_matches) if years_matches else None

    degree = None
    degree_match = DEGREE_RE.search(" ".join(must_lines + other_lines))
    if degree_match:
        degree = DEGREE_CANON.get(_norm(degree_match.group(0)).replace(" ", ""),
                                  "bachelor")

    return {
        "must_have": sorted(set(must_skills)),
        "nice_to_have": sorted(set(nice_skills)),
        "min_years": min_years,
        "degree": degree,
    }

# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def _skills_of_profile(profile: Dict[str, Any]) -> List[str]:
    """Normalized skill list from the extracted profile (plus lexicon hits)."""
    skills = []
    for s in (profile.get("skills") or []):
        norm = _norm(str(s))
        if norm:
            skills.append(norm)
    # Catch skills mentioned in the summary but missing from the list.
    for extra in _find_skills(str(profile.get("summary") or "")):
        if extra not in skills:
            skills.append(extra)
    return skills


def _match_pct(required: List[str], have: List[str]) -> List[str]:
    """Required skills found in the profile (substring both ways)."""
    if not required:
        return []
    matched = []
    for req in required:
        req_n = _norm(req)
        if any(req_n in h or h in req_n for h in have):
            matched.append(req)
    return matched


def score_resume(profile: Dict[str, Any],
                 jd: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deterministic ATS report for one profile vs one parsed JD.
    Weights: must-have 70% + nice-to-have 20% + experience 10%.
    """
    shortlist = float(os.getenv("ATS_SHORTLIST_THRESHOLD", "70"))
    review = float(os.getenv("ATS_REVIEW_THRESHOLD", "40"))

    have = _skills_of_profile(profile)
    must_matched = _match_pct(jd.get("must_have") or [], have)
    nice_matched = _match_pct(jd.get("nice_to_have") or [], have)
    must_missing = [s for s in jd.get("must_have") or [] if s not in must_matched]
    nice_missing = [s for s in jd.get("nice_to_have") or [] if s not in nice_matched]

    must_pct = (100.0 * len(must_matched) / len(jd["must_have"])
                if jd.get("must_have") else 100.0)
    nice_pct = (100.0 * len(nice_matched) / len(jd["nice_to_have"])
                if jd.get("nice_to_have") else 100.0)

    years = profile.get("total_years_experience")
    try:
        years = float(years) if years is not None else None
    except (TypeError, ValueError):
        years = None
    min_years = jd.get("min_years")
    if min_years is None:
        years_ok, years_points = True, 10.0
    elif years is not None and years >= min_years:
        years_ok, years_points = True, 10.0
    else:
        years_ok, years_points = False, 0.0

    score = round(0.70 * must_pct + 0.20 * nice_pct + 0.10 * years_points, 1)

    # Knockout rules (recruiter-style hard filters).
    education_text = " ".join(
        " ".join(str(v) for v in (edu or {}).values() if v)
        if isinstance(edu, dict) else str(edu or "")
        for edu in (profile.get("education") or []))
    knockouts = []
    if min_years is not None:
        knockouts.append({
            "rule": f"minimum {min_years} year(s) of experience",
            "ok": years_ok,
            "detail": (f"profile shows ~{years:g} year(s)"
                       if years is not None else "not found in the resume"),
        })
    if jd.get("degree"):
        degree_ok = jd["degree"] in _norm(education_text) or jd["degree"] == "diploma"
        knockouts.append({
            "rule": f"degree requirement: {jd['degree']}",
            "ok": bool(degree_ok),
            "detail": "found in education" if degree_ok
                      else "not found in the resume education section",
        })

    if knockouts and not all(k["ok"] for k in knockouts):
        decision = "Reject"
    elif score >= shortlist:
        decision = "Shortlist"
    elif score >= review:
        decision = "Review"
    else:
        decision = "Reject"

    gaps = must_missing + [f"(nice to have) {s}" for s in nice_missing]
    tips: List[str] = []
    if must_missing:
        tips.append("If you genuinely have these skills, add the exact keywords "
                    "to the skills section: " + ", ".join(must_missing) + ".")
    if not years_ok and min_years is not None:
        tips.append(f"State your total years of experience explicitly; the JD "
                    f"asks for {min_years}+.")
    if nice_missing:
        tips.append("Optional improvements: " + ", ".join(nice_missing) + ".")
    if not tips:
        tips.append("The resume covers the requirements - tailor the summary "
                    "to echo the JD's key terms before applying.")

    return {
        "decision": decision,
        "score": score,
        "breakdown": {
            "must_have_pct": round(must_pct, 1),
            "nice_to_have_pct": round(nice_pct, 1),
            "experience_points": round(years_points, 1),
        },
        "matched_must_have": must_matched,
        "missing_must_have": must_missing,
        "matched_nice_to_have": nice_matched,
        "missing_nice_to_have": nice_missing,
        "experience": {"profile_years": years, "required_years": min_years,
                       "ok": years_ok},
        "knockouts": knockouts,
        "gaps": gaps,
        "tips": tips,
    }
