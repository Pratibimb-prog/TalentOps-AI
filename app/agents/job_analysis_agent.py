"""Agent 1: Job Analysis Agent."""
from __future__ import annotations

import hashlib
import logging
import os
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from ..services.config import RequirementCategory, RequirementImportance
from ..tools.job_tools import (
    extract_jd_text,
    extract_requirements,
    get_job_requirements,
    normalize_skills,
    save_job_requirements,
)
from .llm_helper import extract_structured_with_llm
from .prompts import JOB_ANALYSIS_SYSTEM_PROMPT
from .state import JobProfile, RecruitmentState

logger = logging.getLogger(__name__)


class _LLMJobExtraction(BaseModel):
    technical_skills: List[str] = Field(default_factory=list)
    experience_requirements: List[str] = Field(default_factory=list)
    education_requirements: List[str] = Field(default_factory=list)
    responsibilities: List[str] = Field(default_factory=list)
    mandatory_qualifications: List[str] = Field(default_factory=list)
    preferred_qualifications: List[str] = Field(default_factory=list)


def _extraction_version() -> str:
    return os.getenv("EXTRACTION_VERSION", "1.0").strip() or "1.0"


async def run_job_analysis_agent(state: RecruitmentState) -> Dict[str, Any]:
    """Extract, structure, validate, and persist job requirements in PostgreSQL."""
    errors = list(state.get("errors") or [])
    jd_doc = state.get("jd_document")

    if not jd_doc or not jd_doc.get("content"):
        errors.append({"agent": "job_analysis", "error": "Job description document is empty or missing."})
        return {"errors": errors, "execution_status": "failed_jd_extraction"}

    filename = jd_doc.get("filename", "job_description.txt")
    content: bytes = jd_doc["content"]
    version = _extraction_version()
    content_hash = hashlib.sha256(content).hexdigest()[:16]
    job_id = f"job_{content_hash}"

    # Check if already persisted for this exact content & extraction version
    existing = get_job_requirements(job_id)
    if existing and existing.extraction_version == version:
        logger.info("Job Analysis Agent cache hit for %s", job_id)
        return {
            "job_id": existing.job_id,
            "job_profile": existing.model_dump(mode="json"),
            "job_requirements": [r.model_dump(mode="json") for r in existing.requirements],
            "errors": errors,
            "execution_status": "jd_analyzed",
        }

    try:
        jd_text = extract_jd_text(content, filename)
    except Exception as exc:
        logger.exception("JD text extraction failed")
        errors.append({"agent": "job_analysis", "error": f"Failed to extract JD text: {exc}"})
        return {"errors": errors, "execution_status": "failed_jd_extraction"}

    if not jd_text or not jd_text.strip():
        errors.append({"agent": "job_analysis", "error": "Extracted job description text is empty."})
        return {"errors": errors, "execution_status": "failed_jd_extraction"}

    # Deterministic structured requirements (sole authority for weights & IDs)
    requirements = extract_requirements(jd_text)

    mandatory = [r.requirement for r in requirements if r.importance == RequirementImportance.MUST_HAVE]
    preferred = [r.requirement for r in requirements if r.importance == RequirementImportance.PREFERRED]
    exp_reqs = [r.requirement for r in requirements if r.category == RequirementCategory.EXPERIENCE]
    edu_reqs = [r.requirement for r in requirements if r.category == RequirementCategory.EDUCATION]
    resps = [r.requirement for r in requirements if r.category == RequirementCategory.RESPONSIBILITIES]
    tech_reqs = [
        r.requirement
        for r in requirements
        if r.category
        in {
            RequirementCategory.TECHNICAL_SKILLS,
            RequirementCategory.PROGRAMMING_LANGUAGES,
            RequirementCategory.FRAMEWORKS_LIBRARIES,
            RequirementCategory.DATABASES,
            RequirementCategory.CLOUD_DEVOPS,
            RequirementCategory.AI_ML,
        }
    ]

    use_llm = bool(state.get("use_llm", False)) or os.getenv("ENABLE_LLM_EXTRACTION", "").lower() == "true"
    llm_data: Optional[_LLMJobExtraction] = None
    if use_llm:
        llm_data = await extract_structured_with_llm(
            system_prompt=JOB_ANALYSIS_SYSTEM_PROMPT,
            document_text=jd_text,
            schema=_LLMJobExtraction,
        )

    if llm_data is not None:
        tech_skills = normalize_skills(tech_reqs + llm_data.technical_skills)
        mandatory = list(dict.fromkeys(mandatory + llm_data.mandatory_qualifications))
        preferred = list(dict.fromkeys(preferred + llm_data.preferred_qualifications))
        exp_reqs = list(dict.fromkeys(exp_reqs + llm_data.experience_requirements))
        edu_reqs = list(dict.fromkeys(edu_reqs + llm_data.education_requirements))
        resps = list(dict.fromkeys(resps + llm_data.responsibilities))
    else:
        tech_skills = normalize_skills(tech_reqs)

    profile = JobProfile(
        job_id=job_id,
        content_hash=content_hash,
        extraction_version=version,
        raw_text=jd_text,
        requirements=requirements,
        mandatory_qualifications=mandatory,
        preferred_qualifications=preferred,
        technical_skills=tech_skills,
        experience_requirements=exp_reqs,
        education_requirements=edu_reqs,
        responsibilities=resps,
        metadata={
            "filename": filename,
            "requirement_count": len(requirements),
            "llm_enriched": llm_data is not None,
        },
    )

    save_job_requirements(profile)
    logger.info("Job Analysis Agent persisted %s (%d requirements)", job_id, len(requirements))

    return {
        "job_id": profile.job_id,
        "job_profile": profile.model_dump(mode="json"),
        "job_requirements": [r.model_dump(mode="json") for r in profile.requirements],
        "errors": errors,
        "execution_status": "jd_analyzed",
    }
