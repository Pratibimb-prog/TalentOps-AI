"""Deterministic weighted scoring engine for candidate evaluation."""
from __future__ import annotations

import logging
from typing import Dict, Sequence, Tuple

from .config import (
    DEFAULT_SCORING_CONFIG,
    EvidenceLevel,
    RequirementImportance,
    RequirementMatch,
    ScoringConfig,
)
from .evaluation_service import build_candidate_evaluation
from .evidence_service import extract_evidence
from .matching_service import match_requirements_to_evidence
from .requirement_service import extract_requirements

logger = logging.getLogger(__name__)


def compute_weighted_score(
    matches: Sequence[RequirementMatch],
    config: ScoringConfig = DEFAULT_SCORING_CONFIG,
) -> float:
    """Calculate the deterministic weighted evidence coverage score in [0, 10].

    Formula:
        Final Score = 10 * Sum(weight * evidence_score) / Sum(all requirement weights)

    Raises ValueError on invalid importance categories, invalid evidence levels,
    or negative weights. Returns 0.0 when ``matches`` is empty.
    """
    if not matches:
        return 0.0

    total_weight = 0.0
    weighted_sum = 0.0

    for match in matches:
        if not isinstance(match, RequirementMatch):
            match = RequirementMatch.model_validate(match)

        # Re-validate against centralized config to ensure consistency
        weight = config.get_weight(RequirementImportance(match.importance))
        ev_score = config.get_evidence_score(EvidenceLevel(match.evidence_level))

        total_weight += weight
        weighted_sum += weight * ev_score

    if total_weight <= 0.0:
        raise ValueError("Total requirement weight must be positive.")

    raw_score = 10.0 * (weighted_sum / total_weight)
    return round(max(0.0, min(10.0, raw_score)), 2)


def calculate_score(
    data: Dict,
    config: ScoringConfig = DEFAULT_SCORING_CONFIG,
) -> Tuple[float, Dict]:
    """Evaluate a candidate's resume against a job description and return (score, details).

    Orchestrates:
    1. JD requirement extraction (cached by JD content hash)
    2. Resume evidence extraction (cached by resume content hash)
    3. Semantic + verified requirement-to-evidence matching
    4. Deterministic weighted scoring
    5. Explainable CandidateEvaluation construction + keyword overlap summary
    """
    if not isinstance(data, dict):
        raise ValueError("Analysis data must be a dictionary.")

    resume_text = data.get("resume_text", "") or ""
    jd_text = data.get("job_description_text", "") or ""

    # --- Requirement-level matching & deterministic scoring ---
    requirements = extract_requirements(jd_text, config=config)
    evidence_units = extract_evidence(resume_text)
    matches = match_requirements_to_evidence(
        requirements=requirements,
        evidence_units=evidence_units,
        resume_text=resume_text,
        config=config,
    )
    score = compute_weighted_score(matches, config=config)
    evaluation = build_candidate_evaluation(overall_score=score, matches=matches)

    # --- Supplementary keyword overlap stats (backward-compatible fields) ---
    resume_kws = set(data.get("resume_keywords", []))
    jd_kws = set(data.get("job_description_keywords", []))
    matched_kws = resume_kws & jd_kws
    missing_kws = jd_kws - resume_kws
    keyword_overlap_ratio = round(len(matched_kws) / len(jd_kws), 2) if jd_kws else 0.0

    details = evaluation.model_dump(mode="json")
    details.update(
        {
            "resume_keyword_count": len(resume_kws),
            "job_description_keyword_count": len(jd_kws),
            "matched_keywords": sorted(matched_kws),
            "missing_keywords": sorted(missing_kws),
            "keyword_overlap_ratio": keyword_overlap_ratio,
        }
    )

    return score, details
