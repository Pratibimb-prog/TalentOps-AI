"""Reusable tools for the Recruitment Recommendation Agent."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from ..agents.llm_helper import extract_structured_with_llm
from ..agents.prompts import INTERVIEW_QUESTIONS_SYSTEM_PROMPT
from ..agents.state import (
    AgentEvaluationResult,
    CandidateComparison,
    InterviewQuestionSet,
    RankedCandidate,
    RecruitmentRecommendation,
    VerificationStatus,
)
from ..services.db import (
    get_all_evaluations_for_job,
    get_recommendation,
    save_recommendation as _db_save_recommendation,
)
from .evaluation_tools import get_skill_gaps


class _LLMQuestions(BaseModel):
    questions: List[str] = Field(..., min_length=1)


def get_all_evaluations(job_id: str) -> List[AgentEvaluationResult]:
    """Retrieve all persisted evaluations for a job_id."""
    raw_list = get_all_evaluations_for_job(job_id)
    return [AgentEvaluationResult.model_validate(item) for item in raw_list]


def rank_candidates(
    evaluations: List[AgentEvaluationResult],
) -> Tuple[List[RankedCandidate], List[Dict[str, Any]]]:
    """Deterministically rank ONLY verified evaluations by score descending.

    Unverified/flagged evaluations are separated into flagged_candidates so they
    never silently enter verified rankings.
    """
    verified: List[AgentEvaluationResult] = []
    flagged: List[Dict[str, Any]] = []

    for ev in evaluations:
        if ev.verification_status == VerificationStatus.VERIFIED:
            verified.append(ev)
        else:
            flagged.append(
                {
                    "candidate_id": ev.candidate_id,
                    "candidate_name": ev.candidate_name or ev.candidate_id,
                    "score": ev.score,
                    "verification_status": ev.verification_status.value,
                    "reason": "Requires human recruiter review before entering verified rankings.",
                }
            )

    verified.sort(
        key=lambda e: (
            -e.score,
            -len(e.matched_requirements),
            e.candidate_name.lower(),
            e.candidate_id,
        )
    )

    ranked: List[RankedCandidate] = []
    for idx, ev in enumerate(verified, start=1):
        reason = (
            f"Ranked #{idx} with deterministic score {ev.score}/10 "
            f"({len(ev.matched_requirements)} strong, "
            f"{len(ev.partially_matched_requirements)} partial, "
            f"{len(ev.missing_requirements)} missing evidence)."
        )
        ranked.append(
            RankedCandidate(
                rank=idx,
                candidate_id=ev.candidate_id,
                candidate_name=ev.candidate_name or ev.candidate_id,
                score=ev.score,
                verification_status=ev.verification_status,
                matched_count=len(ev.matched_requirements),
                partial_count=len(ev.partially_matched_requirements),
                missing_count=len(ev.missing_requirements),
                ranking_reason=reason,
            )
        )

    return ranked, flagged


def compare_candidates(
    ranked: List[RankedCandidate],
    evaluations_by_id: Dict[str, AgentEvaluationResult],
) -> CandidateComparison:
    """Compare verified candidates across deterministic scores and requirements."""
    if not ranked:
        return CandidateComparison(
            summary="No verified candidates available for comparison.",
            candidates_compared=[],
        )

    names = [r.candidate_name for r in ranked]
    strongest_by_req: Dict[str, List[str]] = {}
    for r in ranked:
        ev = evaluations_by_id.get(r.candidate_id)
        if not ev:
            continue
        for req in ev.matched_requirements:
            strongest_by_req.setdefault(req, []).append(r.candidate_name)

    score_diffs: List[str] = []
    if len(ranked) >= 2:
        leader = ranked[0]
        for challenger in ranked[1:]:
            diff = round(leader.score - challenger.score, 2)
            score_diffs.append(
                f"{leader.candidate_name} ({leader.score}/10) leads {challenger.candidate_name} "
                f"({challenger.score}/10) by {diff} points."
            )
        summary = (
            f"Compared {len(ranked)} verified candidates. "
            f"{leader.candidate_name} ranks highest at {leader.score}/10."
        )
    else:
        summary = f"Only 1 verified candidate ({ranked[0].candidate_name}, {ranked[0].score}/10) was evaluated."

    return CandidateComparison(
        summary=summary,
        candidates_compared=names,
        strongest_by_requirement=strongest_by_req,
        score_differences=score_diffs,
    )


async def generate_interview_questions(
    candidate_eval: AgentEvaluationResult,
    use_llm: bool = False,
) -> InterviewQuestionSet:
    """Generate candidate-specific interview questions from skill gaps and strengths."""
    gaps = get_skill_gaps(candidate_eval.details)
    focus_areas = gaps["missing"] + gaps["partially_matched"]

    deterministic_questions: List[str] = []
    for req in gaps["missing"][:3]:
        deterministic_questions.append(
            f"We did not see explicit evidence of '{req}' on your resume—can you describe any hands-on experience or transferable work you have in this area?"
        )
    for req in gaps["partially_matched"][:2]:
        deterministic_questions.append(
            f"Your resume shows partial experience related to '{req}'. Could you walk us through a concrete project or production scenario where you applied it?"
        )
    for req in gaps["matched"][:2]:
        deterministic_questions.append(
            f"Your background highlights '{req}'. What was the most complex technical challenge or trade-off you handled with it?"
        )

    if not deterministic_questions:
        deterministic_questions.append(
            "Walk us through your most relevant recent project and the technical decisions you owned."
        )

    questions = deterministic_questions
    if use_llm:
        prompt_input = (
            f"Candidate: {candidate_eval.candidate_name}\n"
            f"Score: {candidate_eval.score}/10\n"
            f"Matched: {gaps['matched']}\n"
            f"Partially Matched: {gaps['partially_matched']}\n"
            f"Missing Evidence: {gaps['missing']}\n"
        )
        llm_res = await extract_structured_with_llm(
            system_prompt=INTERVIEW_QUESTIONS_SYSTEM_PROMPT,
            document_text=prompt_input,
            schema=_LLMQuestions,
        )
        if llm_res is not None and llm_res.questions:
            questions = llm_res.questions[:5]

    return InterviewQuestionSet(
        candidate_id=candidate_eval.candidate_id,
        candidate_name=candidate_eval.candidate_name or candidate_eval.candidate_id,
        questions=questions,
        focus_areas=focus_areas or gaps["matched"],
    )


def save_recommendation(recommendation: RecruitmentRecommendation) -> None:
    """Persist a RecruitmentRecommendation in PostgreSQL."""
    _db_save_recommendation(
        recommendation.job_id,
        recommendation.model_dump(mode="json"),
    )


def load_recommendation(job_id: str) -> Optional[RecruitmentRecommendation]:
    """Load a persisted RecruitmentRecommendation by job_id."""
    raw = get_recommendation(job_id)
    if not raw:
        return None
    return RecruitmentRecommendation.model_validate(raw)
