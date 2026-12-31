"""Agent 3: Candidate Evaluation Agent."""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from ..tools.evaluation_tools import (
    calculate_match_score,
    get_candidate_profile,
    get_job_requirements,
    get_skill_gaps,
    save_evaluation,
)
from .llm_helper import extract_structured_with_llm
from .prompts import EVALUATION_EXPLANATION_SYSTEM_PROMPT
from .state import (
    AgentEvaluationResult,
    CandidateProfile,
    JobProfile,
    RecruitmentState,
    VerificationStatus,
)

logger = logging.getLogger(__name__)


class _LLMEvaluationExplanation(BaseModel):
    explanation: str = Field(..., min_length=1)
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)


async def run_candidate_evaluation_agent(state: RecruitmentState) -> Dict[str, Any]:
    """Evaluate every candidate deterministically against the job profile and persist results."""
    errors = list(state.get("errors") or [])
    job_id = state.get("job_id", "")
    candidate_ids = state.get("candidate_ids") or []

    job_profile_raw = state.get("job_profile")
    job_profile: Optional[JobProfile] = (
        JobProfile.model_validate(job_profile_raw)
        if job_profile_raw
        else (get_job_requirements(job_id) if job_id else None)
    )

    if job_profile is None:
        errors.append({"agent": "candidate_evaluation", "error": "Job profile not found for evaluation."})
        return {"evaluations": {}, "errors": errors, "execution_status": "failed_evaluation"}

    use_llm = bool(state.get("use_llm", False)) or os.getenv("ENABLE_LLM_EXTRACTION", "").lower() == "true"
    evaluations: Dict[str, Dict[str, Any]] = {}
    profiles_in_state = state.get("candidate_profiles") or {}

    for cid in candidate_ids:
        try:
            prof_raw = profiles_in_state.get(cid)
            cand_profile = (
                CandidateProfile.model_validate(prof_raw)
                if prof_raw
                else get_candidate_profile(cid)
            )
            if cand_profile is None:
                errors.append({"agent": "candidate_evaluation", "candidate_id": cid, "error": "Candidate profile not found."})
                continue

            # Deterministic Python scoring engine is the sole authority for numerical scores
            score, details = calculate_match_score(job_profile, cand_profile)
            gaps = get_skill_gaps(details)

            explanation = details.get("explanation", "")
            strengths = list(details.get("key_strengths", []))
            weaknesses = list(details.get("areas_requiring_improvement", []))

            if use_llm:
                summary_prompt_input = (
                    f"Candidate: {cand_profile.candidate_name}\n"
                    f"Deterministic Score: {score}/10\n"
                    f"Strongly Matched: {gaps['matched']}\n"
                    f"Partially Matched: {gaps['partially_matched']}\n"
                    f"Missing Evidence: {gaps['missing']}\n"
                )
                llm_exp = await extract_structured_with_llm(
                    system_prompt=EVALUATION_EXPLANATION_SYSTEM_PROMPT,
                    document_text=summary_prompt_input,
                    schema=_LLMEvaluationExplanation,
                )
                if llm_exp is not None:
                    explanation = llm_exp.explanation
                    if llm_exp.strengths:
                        strengths = llm_exp.strengths
                    if llm_exp.weaknesses:
                        weaknesses = llm_exp.weaknesses

            eval_id = f"{job_profile.job_id}:{cand_profile.candidate_id}"
            eval_result = AgentEvaluationResult(
                eval_id=eval_id,
                job_id=job_profile.job_id,
                candidate_id=cand_profile.candidate_id,
                candidate_name=cand_profile.candidate_name,
                score=score,
                matched_requirements=gaps["matched"],
                partially_matched_requirements=gaps["partially_matched"],
                missing_requirements=gaps["missing"],
                strengths=strengths,
                weaknesses=weaknesses,
                explanation=explanation,
                details=details,
                verification_status=VerificationStatus.INCONCLUSIVE,
            )
            save_evaluation(eval_result)
            evaluations[cand_profile.candidate_id] = eval_result.model_dump(mode="json")
            logger.info("Candidate Evaluation Agent scored %s -> %.2f/10", cand_profile.candidate_name, score)
        except Exception as exc:
            logger.warning("Evaluation failed for candidate %s: %s", cid, exc)
            errors.append({"agent": "candidate_evaluation", "candidate_id": cid, "error": str(exc)})

    status = "evaluated" if evaluations else "failed_evaluation"
    return {
        "evaluations": evaluations,
        "errors": errors,
        "execution_status": status,
    }
