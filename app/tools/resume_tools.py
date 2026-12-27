"""Reusable tools for the Resume Analysis Agent, wrapping existing services."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from ..agents.state import CandidateProfile
from ..services.analysis import extract_education, extract_location, extract_text_from_bytes
from ..services.db import (
    get_candidate_profile,
    get_candidate_profile_by_hash,
    save_candidate_profile as _db_save_candidate_profile,
)
from ..services.evidence_service import extract_evidence
from .job_tools import _SKILL_ALIASES, normalize_skills

_EXPLICIT_YEARS_RE = re.compile(r"(?i)\b(\d{1,2}(?:\.\d+)?)\+?\s+years?\s+(?:of\s+)?(?:experience|exp)\b")


def extract_resume_text(content: bytes, filename: str = "") -> str:
    """Extract raw text from an uploaded resume file."""
    return extract_text_from_bytes(content, filename)


def _extract_supported_skills(resume_text: str, evidence_units: List[Any]) -> Dict[str, List[str]]:
    """Find canonical skills in resume text and associate each with verbatim evidence."""
    skill_evidence: Dict[str, List[str]] = {}
    lower_text = resume_text.lower()

    for alias, canonical in _SKILL_ALIASES.items():
        pattern = re.compile(r"(?i)(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])")
        if not pattern.search(lower_text):
            continue
        ev_list = skill_evidence.setdefault(canonical, [])
        for unit in evidence_units:
            if pattern.search(unit.text) and unit.text not in ev_list:
                ev_list.append(unit.text)

    return skill_evidence


def extract_candidate_details(resume_text: str) -> Dict[str, Any]:
    """Extract structured candidate details from resume text using existing services."""
    education = extract_education(resume_text)
    location = extract_location(resume_text)
    evidence_units = extract_evidence(resume_text)

    work_experience: List[str] = []
    internships: List[str] = []
    projects: List[str] = []
    achievements: List[str] = []
    certifications: List[str] = []

    for unit in evidence_units:
        sec = unit.section
        txt = unit.text
        if sec == "experience":
            if re.search(r"(?i)\bintern(ship)?\b", txt):
                internships.append(txt)
            else:
                work_experience.append(txt)
        elif sec == "projects":
            projects.append(txt)
        elif sec == "certifications":
            if re.search(r"(?i)\b(award|honor|achievement|winner|rank)\b", txt):
                achievements.append(txt)
            else:
                certifications.append(txt)

    skill_evidence_map = _extract_supported_skills(resume_text, evidence_units)

    # Estimate years of experience ONLY when explicitly stated in resume text
    years_matches = [float(m.group(1)) for m in _EXPLICIT_YEARS_RE.finditer(resume_text)]
    estimated_years = max(years_matches) if years_matches else None

    return {
        "education": education,
        "location": location,
        "evidence_units": evidence_units,
        "work_experience": work_experience,
        "internships": internships,
        "projects": projects,
        "achievements": achievements,
        "certifications": certifications,
        "skill_evidence_map": skill_evidence_map,
        "technical_skills": normalize_skills(list(skill_evidence_map.keys())),
        "estimated_experience_years": estimated_years,
    }


def save_candidate_profile(profile: CandidateProfile) -> None:
    """Persist a structured CandidateProfile in PostgreSQL."""
    _db_save_candidate_profile(profile.model_dump(mode="json"))


def retrieve_candidate_profile(
    candidate_id: str = "",
    content_hash: str = "",
    extraction_version: str = "1.0",
) -> Optional[CandidateProfile]:
    """Retrieve a persisted CandidateProfile by candidate_id or (content_hash, extraction_version)."""
    raw = None
    if content_hash:
        raw = get_candidate_profile_by_hash(content_hash, extraction_version)
    if raw is None and candidate_id:
        raw = get_candidate_profile(candidate_id)
    if not raw:
        return None
    return CandidateProfile.model_validate(raw)
