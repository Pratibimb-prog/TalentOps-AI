"""Agent 2: Resume Analysis Agent."""
from __future__ import annotations

import hashlib
import logging
import os
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from ..tools.job_tools import normalize_skills
from ..tools.resume_tools import (
    extract_candidate_details,
    extract_resume_text,
    retrieve_candidate_profile,
    save_candidate_profile,
)
from .llm_helper import extract_structured_with_llm
from .prompts import RESUME_ANALYSIS_SYSTEM_PROMPT
from .state import CandidateProfile, ConfidenceLevel, RecruitmentState, SkillEvidence

logger = logging.getLogger(__name__)


class _LLMResumeExtraction(BaseModel):
    technical_skills: List[str] = Field(default_factory=list)
    work_experience: List[str] = Field(default_factory=list)
    internships: List[str] = Field(default_factory=list)
    projects: List[str] = Field(default_factory=list)
    achievements: List[str] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)
    estimated_experience_years: Optional[float] = None
    confidence: ConfidenceLevel = ConfidenceLevel.MEDIUM


def _extraction_version() -> str:
    return os.getenv("EXTRACTION_VERSION", "1.0").strip() or "1.0"


def _compute_confidence(details: Dict[str, Any], resume_text: str) -> ConfidenceLevel:
    signals = sum(
        1
        for key in ("technical_skills", "work_experience", "projects", "education")
        if details.get(key)
    )
    if signals >= 3 and len(resume_text.strip()) >= 80:
        return ConfidenceLevel.HIGH
    if signals >= 1:
        return ConfidenceLevel.MEDIUM
    return ConfidenceLevel.LOW


async def run_resume_analysis_agent(state: RecruitmentState) -> Dict[str, Any]:
    """Process uploaded resumes into validated CandidateProfiles and persist in PostgreSQL.

    Skips re-parsing when a resume with the same content_hash and extraction_version
    already exists in PostgreSQL. Continues processing remaining resumes if one fails.
    """
    errors = list(state.get("errors") or [])
    resume_docs = state.get("resume_documents") or []
    version = _extraction_version()
    use_llm = bool(state.get("use_llm", False)) or os.getenv("ENABLE_LLM_EXTRACTION", "").lower() == "true"

    candidate_ids: List[str] = []
    candidate_profiles: Dict[str, Dict[str, Any]] = {}

    if not resume_docs:
        errors.append({"agent": "resume_analysis", "error": "No resume documents provided."})
        return {
            "candidate_ids": candidate_ids,
            "candidate_profiles": candidate_profiles,
            "errors": errors,
            "execution_status": "failed_no_resumes",
        }

    for idx, doc in enumerate(resume_docs):
        filename = doc.get("filename", f"resume_{idx + 1}.txt")
        content = doc.get("content")
        if not content:
            errors.append({"agent": "resume_analysis", "candidate": filename, "error": "Empty resume file."})
            continue

        content_hash = hashlib.sha256(content).hexdigest()[:16]
        candidate_id = f"cand_{content_hash}"

        # Avoid repeatedly parsing resumes that were already processed for this version
        existing = retrieve_candidate_profile(
            candidate_id=candidate_id,
            content_hash=content_hash,
            extraction_version=version,
        )
        if existing is not None:
            logger.info("Resume Analysis Agent cache hit for %s (%s)", candidate_id, filename)
            existing_copy = existing.model_copy(update={"cached_hit": True})
            candidate_ids.append(existing_copy.candidate_id)
            candidate_profiles[existing_copy.candidate_id] = existing_copy.model_dump(mode="json")
            continue

        try:
            resume_text = extract_resume_text(content, filename)
            if not resume_text or not resume_text.strip():
                raise ValueError("Extracted resume text is empty.")

            details = extract_candidate_details(resume_text)
            skill_evidence_map: Dict[str, List[str]] = details["skill_evidence_map"]

            llm_data: Optional[_LLMResumeExtraction] = None
            if use_llm:
                llm_data = await extract_structured_with_llm(
                    system_prompt=RESUME_ANALYSIS_SYSTEM_PROMPT,
                    document_text=resume_text,
                    schema=_LLMResumeExtraction,
                )

            skills_list = list(details["technical_skills"])
            work_exp = list(details["work_experience"])
            internships = list(details["internships"])
            projects = list(details["projects"])
            achievements = list(details["achievements"])
            certifications = list(details["certifications"])
            est_years = details["estimated_experience_years"]

            if llm_data is not None:
                # Only include LLM-suggested skills if verbatim evidence exists in resume_text
                for raw_skill in normalize_skills(llm_data.technical_skills):
                    if raw_skill.lower() in resume_text.lower() and raw_skill not in skills_list:
                        skills_list.append(raw_skill)
                        skill_evidence_map.setdefault(raw_skill, [])
                work_exp = list(dict.fromkeys(work_exp + [w for w in llm_data.work_experience if w in resume_text]))
                internships = list(dict.fromkeys(internships + [i for i in llm_data.internships if i in resume_text]))
                projects = list(dict.fromkeys(projects + [p for p in llm_data.projects if p in resume_text]))
                achievements = list(dict.fromkeys(achievements + [a for a in llm_data.achievements if a in resume_text]))
                certifications = list(dict.fromkeys(certifications + [c for c in llm_data.certifications if c in resume_text]))
                if est_years is None and llm_data.estimated_experience_years is not None:
                    est_years = llm_data.estimated_experience_years

            skills_with_evidence: List[SkillEvidence] = []
            for sk in skills_list:
                ev = skill_evidence_map.get(sk, [])
                conf = ConfidenceLevel.HIGH if ev else ConfidenceLevel.LOW
                skills_with_evidence.append(
                    SkillEvidence(
                        skill=sk,
                        normalized_skill=sk,
                        supporting_evidence=ev,
                        confidence=conf,
                    )
                )

            profile = CandidateProfile(
                candidate_id=candidate_id,
                candidate_name=filename,
                content_hash=content_hash,
                extraction_version=version,
                raw_text=resume_text,
                technical_skills=skills_list,
                skills_with_evidence=skills_with_evidence,
                education=details["education"],
                location=details["location"],
                work_experience=work_exp,
                internships=internships,
                projects=projects,
                achievements=achievements,
                certifications=certifications,
                estimated_experience_years=est_years,
                confidence=_compute_confidence(details, resume_text),
                cached_hit=False,
            )

            save_candidate_profile(profile)
            candidate_ids.append(profile.candidate_id)
            candidate_profiles[profile.candidate_id] = profile.model_dump(mode="json")
            logger.info("Resume Analysis Agent persisted %s (%s)", candidate_id, filename)
        except Exception as exc:
            logger.warning("Failed to process resume %s: %s", filename, exc)
            errors.append({"agent": "resume_analysis", "candidate": filename, "error": str(exc)})

    status = "phase1_completed" if candidate_ids else "failed_no_valid_resumes"
    return {
        "candidate_ids": candidate_ids,
        "candidate_profiles": candidate_profiles,
        "errors": errors,
        "execution_status": status,
    }
