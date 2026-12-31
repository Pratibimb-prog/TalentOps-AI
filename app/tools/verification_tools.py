"""Reusable tools for the Verification Agent."""
from __future__ import annotations

import re
from typing import List, Sequence

from ..agents.state import (
    CandidateProfile,
    VerificationFlag,
    VerificationResult,
    VerificationStatus,
)
from ..services.config import EvidenceUnit
from ..services.db import update_agent_verification
from ..services.evidence_service import extract_evidence
from .resume_tools import retrieve_candidate_profile


def retrieve_resume_evidence(resume_text: str) -> List[EvidenceUnit]:
    """Extract verbatim evidence units from a candidate's resume text."""
    return extract_evidence(resume_text)


def verify_skill_claim(
    claim: str,
    resume_text: str,
    evidence_units: Sequence[EvidenceUnit],
) -> bool:
    """Programmatically verify whether a claim or skill is supported in the resume text."""
    if not claim or not resume_text:
        return False
    # Direct verbatim check
    if claim in resume_text:
        return True
    # Case-insensitive whole-token check for skill names
    pattern = re.compile(r"(?i)(?<![a-z0-9])" + re.escape(claim.strip()) + r"(?![a-z0-9])")
    if pattern.search(resume_text):
        return True
    # Check against extracted evidence units
    lowered = claim.strip().lower()
    return any(lowered in unit.text.lower() for unit in evidence_units)


def flag_inconsistency(flag_type: str, claim: str, message: str) -> VerificationFlag:
    """Create an objective verification flag reporting evidence limitations."""
    return VerificationFlag(flag_type=flag_type, claim=claim, message=message)


def update_evaluation_status(
    eval_id: str,
    status: VerificationStatus,
    verification: VerificationResult,
) -> None:
    """Persist verification status and VerificationResult in PostgreSQL."""
    update_agent_verification(
        eval_id=eval_id,
        status=status.value,
        verification=verification.model_dump(mode="json"),
    )
