"""Shared LangGraph RecruitmentState and Pydantic schemas for Phase 1 agents."""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, TypedDict
from pydantic import BaseModel, Field

from ..services.config import JDRequirement


class ConfidenceLevel(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class VerificationStatus(str, Enum):
    VERIFIED = "verified"
    REQUIRES_REVIEW = "requires_review"
    INCONCLUSIVE = "inconclusive"


class VerificationFlag(BaseModel):
    flag_type: str
    claim: str
    message: str


class VerificationResult(BaseModel):
    eval_id: str
    candidate_id: str
    status: VerificationStatus
    verified_claims: List[str] = Field(default_factory=list)
    unsupported_claims: List[str] = Field(default_factory=list)
    flags: List[VerificationFlag] = Field(default_factory=list)
    summary: str
    eligible_for_verified_ranking: bool = False


class AgentEvaluationResult(BaseModel):
    eval_id: str
    job_id: str
    candidate_id: str
    candidate_name: str = ""
    score: float = Field(..., ge=0.0, le=10.0)
    matched_requirements: List[str] = Field(default_factory=list)
    partially_matched_requirements: List[str] = Field(default_factory=list)
    missing_requirements: List[str] = Field(default_factory=list)
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)
    explanation: str
    details: Dict[str, Any] = Field(default_factory=dict)
    verification_status: VerificationStatus = VerificationStatus.INCONCLUSIVE


class RankedCandidate(BaseModel):
    rank: int = Field(..., ge=1)
    candidate_id: str
    candidate_name: str = ""
    score: float = Field(..., ge=0.0, le=10.0)
    verification_status: VerificationStatus
    matched_count: int = 0
    partial_count: int = 0
    missing_count: int = 0
    ranking_reason: str = ""


class CandidateComparison(BaseModel):
    summary: str
    candidates_compared: List[str] = Field(default_factory=list)
    strongest_by_requirement: Dict[str, List[str]] = Field(default_factory=dict)
    score_differences: List[str] = Field(default_factory=list)


class InterviewQuestionSet(BaseModel):
    candidate_id: str
    candidate_name: str = ""
    questions: List[str] = Field(default_factory=list)
    focus_areas: List[str] = Field(default_factory=list)


class RecruitmentRecommendation(BaseModel):
    job_id: str
    ranked_candidates: List[RankedCandidate] = Field(default_factory=list)
    flagged_candidates: List[Dict[str, Any]] = Field(default_factory=list)
    comparison: CandidateComparison
    interview_questions: Dict[str, InterviewQuestionSet] = Field(default_factory=dict)
    recommendation_summary: str
    human_decision_required: bool = True


class SkillEvidence(BaseModel):
    skill: str = Field(..., min_length=1)
    normalized_skill: str = Field(..., min_length=1)
    supporting_evidence: List[str] = Field(default_factory=list)
    confidence: ConfidenceLevel = ConfidenceLevel.MEDIUM


class JobProfile(BaseModel):
    job_id: str = Field(..., min_length=1)
    content_hash: str = Field(..., min_length=1)
    extraction_version: str = Field(default="1.0")
    raw_text: str = ""
    requirements: List[JDRequirement] = Field(default_factory=list)
    mandatory_qualifications: List[str] = Field(default_factory=list)
    preferred_qualifications: List[str] = Field(default_factory=list)
    technical_skills: List[str] = Field(default_factory=list)
    experience_requirements: List[str] = Field(default_factory=list)
    education_requirements: List[str] = Field(default_factory=list)
    responsibilities: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class CandidateProfile(BaseModel):
    candidate_id: str = Field(..., min_length=1)
    candidate_name: str = ""
    content_hash: str = Field(..., min_length=1)
    extraction_version: str = Field(default="1.0")
    raw_text: str = ""
    technical_skills: List[str] = Field(default_factory=list)
    skills_with_evidence: List[SkillEvidence] = Field(default_factory=list)
    education: List[Dict[str, str]] = Field(default_factory=list)
    location: str = ""
    work_experience: List[str] = Field(default_factory=list)
    internships: List[str] = Field(default_factory=list)
    projects: List[str] = Field(default_factory=list)
    achievements: List[str] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)
    estimated_experience_years: Optional[float] = None
    confidence: ConfidenceLevel = ConfidenceLevel.MEDIUM
    cached_hit: bool = False


class UploadedDocumentInput(TypedDict):
    filename: str
    content: bytes


class RecruitmentState(TypedDict, total=False):
    # Input documents
    jd_document: UploadedDocumentInput
    resume_documents: List[UploadedDocumentInput]
    use_llm: bool

    # Phase 1 outputs
    job_id: str
    job_profile: Dict[str, Any]
    job_requirements: List[Dict[str, Any]]
    candidate_ids: List[str]
    candidate_profiles: Dict[str, Dict[str, Any]]

    # Phase 2 outputs
    evaluations: Dict[str, Dict[str, Any]]
    verification_results: Dict[str, Dict[str, Any]]
    verified_candidate_ids: List[str]

    # Future phase (reserved in shared state)
    rankings: List[Dict[str, Any]]
    recommendations: Dict[str, Any]

    # Execution tracking
    errors: List[Dict[str, str]]
    execution_status: str
