"""Agent 4: Verification Agent."""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List

from ..tools.verification_tools import (
    flag_inconsistency,
    retrieve_candidate_profile,
    retrieve_resume_evidence,
    update_evaluation_status,
    verify_skill_claim,
)
from .state import (
    AgentEvaluationResult,
    CandidateProfile,
    RecruitmentState,
    VerificationFlag,
    VerificationResult,
    VerificationStatus,
)

logger = logging.getLogger(__name__)


async def run_verification_agent(state: RecruitmentState) -> Dict[str, Any]:
    """Verify evaluation claims against resume evidence and filter verified candidates."""
    errors = list(state.get("errors") or [])
    evaluations_in_state = state.get("evaluations") or {}
    profiles_in_state = state.get("candidate_profiles") or {}

    verification_results: Dict[str, Dict[str, Any]] = {}
    verified_candidate_ids: List[str] = []
    updated_evaluations: Dict[str, Dict[str, Any]] = {}

    for cid, eval_raw in evaluations_in_state.items():
        try:
            ev_result = AgentEvaluationResult.model_validate(eval_raw)
            prof_raw = profiles_in_state.get(cid)
            cand_profile = (
                CandidateProfile.model_validate(prof_raw)
                if prof_raw
                else retrieve_candidate_profile(candidate_id=cid)
            )
            if cand_profile is None or not cand_profile.raw_text.strip():
                flags = [
                    flag_inconsistency(
                        "missing_source_document",
                        cid,
                        "Source resume text is unavailable for evidence verification.",
                    )
                ]
                ver = VerificationResult(
                    eval_id=ev_result.eval_id,
                    candidate_id=cid,
                    status=VerificationStatus.INCONCLUSIVE,
                    flags=flags,
                    summary="Verification inconclusive: source resume text is unavailable.",
                    eligible_for_verified_ranking=False,
                )
                update_evaluation_status(ev_result.eval_id, ver.status, ver)
                verification_results[cid] = ver.model_dump(mode="json")
                ev_result.verification_status = ver.status
                updated_evaluations[cid] = ev_result.model_dump(mode="json")
                continue

            resume_text = cand_profile.raw_text
            evidence_units = retrieve_resume_evidence(resume_text)
            verified_claims: List[str] = []
            unsupported_claims: List[str] = []
            flags: List[VerificationFlag] = []

            # 1. Verify supporting excerpts in requirement_breakdown exist verbatim in resume
            breakdown = ev_result.details.get("requirement_breakdown", [])
            for req_item in breakdown:
                level = req_item.get("evidence_level")
                supporting = req_item.get("supporting_evidence", [])
                req_text = req_item.get("requirement", "")
                if level in ("strong", "partial"):
                    if not supporting:
                        unsupported_claims.append(req_text)
                        flags.append(
                            flag_inconsistency(
                                "missing_supporting_excerpt",
                                req_text,
                                f"Requirement '{req_text}' was marked '{level}' without supporting resume excerpts.",
                            )
                        )
                    else:
                        all_verified = all(
                            verify_skill_claim(s.get("text", ""), resume_text, evidence_units)
                            for s in supporting
                        )
                        if all_verified:
                            verified_claims.append(req_text)
                        else:
                            unsupported_claims.append(req_text)
                            flags.append(
                                flag_inconsistency(
                                    "unverified_excerpt",
                                    req_text,
                                    f"Supporting excerpt for '{req_text}' could not be verified verbatim in the resume.",
                                )
                            )

            # 2. Verify extracted candidate skills against resume text
            for skill in cand_profile.technical_skills:
                if not verify_skill_claim(skill, resume_text, evidence_units):
                    unsupported_claims.append(skill)
                    flags.append(
                        flag_inconsistency(
                            "unsupported_skill_claim",
                            skill,
                            f"Skill '{skill}' in candidate profile was not verified in source resume text.",
                        )
                    )

            # 3. Check estimated experience years has explicit support
            if cand_profile.estimated_experience_years is not None:
                years_str = str(int(cand_profile.estimated_experience_years))
                if not re.search(rf"(?i)\b{re.escape(years_str)}\+?\s+years?\b", resume_text):
                    flags.append(
                        flag_inconsistency(
                            "ambiguous_experience",
                            f"{cand_profile.estimated_experience_years} years",
                            "Estimated experience duration could not be directly verified in resume text.",
                        )
                    )

            # Determine final objective verification status
            if not evidence_units:
                status = VerificationStatus.INCONCLUSIVE
                summary = "Verification inconclusive: no verifiable evidence units extracted from resume."
                eligible = False
            elif flags or unsupported_claims:
                status = VerificationStatus.REQUIRES_REVIEW
                summary = (
                    f"Evaluation requires recruiter review: {len(flags)} evidence limitation(s) or "
                    f"unverified claim(s) flagged."
                )
                eligible = False
            else:
                status = VerificationStatus.VERIFIED
                summary = (
                    f"Evaluation verified against resume evidence ({len(verified_claims)} requirement claim(s) checked)."
                )
                eligible = True
                verified_candidate_ids.append(cid)

            ver = VerificationResult(
                eval_id=ev_result.eval_id,
                candidate_id=cid,
                status=status,
                verified_claims=verified_claims,
                unsupported_claims=unsupported_claims,
                flags=flags,
                summary=summary,
                eligible_for_verified_ranking=eligible,
            )
            update_evaluation_status(ev_result.eval_id, status, ver)
            verification_results[cid] = ver.model_dump(mode="json")
            ev_result.verification_status = status
            updated_evaluations[cid] = ev_result.model_dump(mode="json")
        except Exception as exc:
            logger.warning("Verification failed for candidate %s: %s", cid, exc)
            errors.append({"agent": "verification", "candidate_id": cid, "error": str(exc)})

    return {
        "evaluations": updated_evaluations,
        "verification_results": verification_results,
        "verified_candidate_ids": verified_candidate_ids,
        "errors": errors,
        "execution_status": "phase2_completed",
    }
