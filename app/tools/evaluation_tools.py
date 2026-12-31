"""Reusable tools for the Candidate Evaluation Agent."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from ..agents.state import AgentEvaluationResult, CandidateProfile, JobProfile
from ..services.config import DEFAULT_SCORING_CONFIG, ScoringConfig
from ..services.db import save_agent_evaluation
from ..services.scoring import calculate_score
from .job_tools import get_job_requirements
from .resume_tools import retrieve_candidate_profile


def get_candidate_profile(candidate_id: str) -> CandidateProfile | None:
    """Retrieve a persisted CandidateProfile by candidate_id."""
    return retrieve_candidate_profile(candidate_id=candidate_id)


def calculate_match_score(
    job_profile: JobProfile,
    candidate_profile: CandidateProfile,
    config: ScoringConfig = DEFAULT_SCORING_CONFIG,
) -> Tuple[float, Dict[str, Any]]:
    """Calculate deterministic match score using the existing Python scoring service.

    The scoring service is the sole authority for numerical scores.
    """
    payload = {
        "resume_text": candidate_profile.raw_text,
        "job_description_text": job_profile.raw_text,
        "resume_keywords": [s.lower() for s in candidate_profile.technical_skills],
        "job_description_keywords": [s.lower() for s in job_profile.technical_skills],
    }
    return calculate_score(payload, config=config)


def get_skill_gaps(details: Dict[str, Any]) -> Dict[str, List[str]]:
    """Extract matched, partially matched, and missing requirement lists from evaluation details."""
    return {
        "matched": list(details.get("strongly_matched_requirements", [])),
        "partially_matched": list(details.get("partially_matched_requirements", [])),
        "missing": list(details.get("missing_evidence_requirements", [])),
    }


def save_evaluation(eval_result: AgentEvaluationResult) -> None:
    """Persist an AgentEvaluationResult in PostgreSQL."""
    save_agent_evaluation(eval_result.model_dump(mode="json"))
