"""Generate an explainable, structured candidate evaluation."""
from __future__ import annotations

from typing import Dict, List, Sequence

from .config import (
    CandidateEvaluation,
    EvidenceLevel,
    EvidenceUnit,
    RequirementMatch,
)


def build_candidate_evaluation(
    overall_score: float,
    matches: Sequence[RequirementMatch],
) -> CandidateEvaluation:
    """Build a structured, explainable CandidateEvaluation from requirement matches."""
    if not matches:
        return CandidateEvaluation(
            overall_score=0.0,
            explanation="No job description requirements were available to evaluate against.",
            key_strengths=[],
            areas_requiring_improvement=[],
        )

    strongly_matched: List[str] = []
    partially_matched: List[str] = []
    missing_evidence: List[str] = []
    key_strengths: List[str] = []
    areas_for_improvement: List[str] = []

    seen_excerpts: Dict[str, EvidenceUnit] = {}

    for m in matches:
        for ev in m.supporting_evidence:
            if ev.evidence_id not in seen_excerpts:
                seen_excerpts[ev.evidence_id] = ev

        if m.evidence_level == EvidenceLevel.STRONG:
            strongly_matched.append(m.requirement)
            sections = ", ".join(dict.fromkeys(e.section for e in m.supporting_evidence)) or "resume"
            key_strengths.append(
                f"[{m.importance.value}] {m.requirement} (demonstrated in {sections})"
            )
        elif m.evidence_level == EvidenceLevel.PARTIAL:
            partially_matched.append(m.requirement)
            areas_for_improvement.append(
                f"[{m.importance.value}] Only partial evidence found in the resume for: {m.requirement}"
            )
        else:
            missing_evidence.append(m.requirement)
            areas_for_improvement.append(
                f"[{m.importance.value}] Evidence not found in the resume for: {m.requirement}"
            )

    explanation = (
        f"Weighted evidence coverage is {overall_score}/10 across {len(matches)} requirement(s): "
        f"{len(strongly_matched)} strong, {len(partially_matched)} partial, and "
        f"{len(missing_evidence)} with evidence not found in the resume."
    )

    return CandidateEvaluation(
        overall_score=overall_score,
        strongly_matched_requirements=strongly_matched,
        partially_matched_requirements=partially_matched,
        missing_evidence_requirements=missing_evidence,
        requirement_breakdown=list(matches),
        supporting_excerpts=list(seen_excerpts.values()),
        explanation=explanation,
        key_strengths=key_strengths,
        areas_requiring_improvement=areas_for_improvement,
    )
