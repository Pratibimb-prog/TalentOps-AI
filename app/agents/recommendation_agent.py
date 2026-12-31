"""Agent 5: Recruitment Recommendation Agent."""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List

from pydantic import BaseModel, Field

from ..tools.recommendation_tools import (
    compare_candidates,
    generate_interview_questions,
    get_all_evaluations,
    rank_candidates,
    save_recommendation,
)
from .llm_helper import extract_structured_with_llm
from .prompts import RECOMMENDATION_SYSTEM_PROMPT
from .state import (
    AgentEvaluationResult,
    InterviewQuestionSet,
    RecruitmentRecommendation,
    RecruitmentState,
)

logger = logging.getLogger(__name__)


class _LLMRecommendationSummary(BaseModel):
    recommendation_summary: str = Field(..., min_length=1)


async def run_recommendation_agent(state: RecruitmentState) -> Dict[str, Any]:
    """Rank verified candidates, compare them, generate interview questions, and persist recommendations."""
    errors = list(state.get("errors") or [])
    job_id = state.get("job_id", "")
    evals_in_state = state.get("evaluations") or {}
    use_llm = bool(state.get("use_llm", False)) or os.getenv("ENABLE_LLM_EXTRACTION", "").lower() == "true"

    # Prefer state evaluations (already updated by Verification Agent), fallback to DB
    eval_objects: List[AgentEvaluationResult] = []
    if evals_in_state:
        for raw in evals_in_state.values():
            eval_objects.append(AgentEvaluationResult.model_validate(raw))
    elif job_id:
        eval_objects = get_all_evaluations(job_id)

    if not eval_objects:
        errors.append({"agent": "recommendation", "error": "No candidate evaluations available."})
        return {
            "rankings": [],
            "recommendations": {},
            "errors": errors,
            "execution_status": "failed_no_evaluations",
        }

    evals_by_id = {ev.candidate_id: ev for ev in eval_objects}
    ranked, flagged = rank_candidates(eval_objects)
    comparison = compare_candidates(ranked, evals_by_id)

    interview_questions: Dict[str, InterviewQuestionSet] = {}
    for ev in eval_objects:
        q_set = await generate_interview_questions(ev, use_llm=use_llm)
        interview_questions[ev.candidate_id] = q_set

    if ranked:
        top = ranked[0]
        default_summary = (
            f"Advisory ranking based on verified deterministic evidence coverage: "
            f"{top.candidate_name} leads with {top.score}/10. "
            f"{len(flagged)} candidate(s) require recruiter review. "
            f"Final hiring decisions remain with human recruiters."
        )
    else:
        default_summary = (
            f"No evaluations passed automated verification; {len(flagged)} candidate(s) "
            f"require human recruiter review before ranking. Final decisions remain with human recruiters."
        )

    summary = default_summary
    if use_llm and ranked:
        prompt_input = (
            f"Ranked Candidates: {[r.model_dump(mode='json') for r in ranked]}\n"
            f"Flagged for Review: {flagged}\n"
            f"Comparison: {comparison.summary}\n"
        )
        llm_sum = await extract_structured_with_llm(
            system_prompt=RECOMMENDATION_SYSTEM_PROMPT,
            document_text=prompt_input,
            schema=_LLMRecommendationSummary,
        )
        if llm_sum is not None:
            summary = llm_sum.recommendation_summary

    recommendation = RecruitmentRecommendation(
        job_id=job_id,
        ranked_candidates=ranked,
        flagged_candidates=flagged,
        comparison=comparison,
        interview_questions=interview_questions,
        recommendation_summary=summary,
        human_decision_required=True,
    )

    save_recommendation(recommendation)
    logger.info(
        "Recommendation Agent persisted %s (%d ranked, %d flagged)",
        job_id,
        len(ranked),
        len(flagged),
    )

    return {
        "rankings": [r.model_dump(mode="json") for r in ranked],
        "recommendations": recommendation.model_dump(mode="json"),
        "errors": errors,
        "execution_status": "completed",
    }
