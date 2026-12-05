"""Centralized configuration and Pydantic models for requirement-level scoring."""
from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class RequirementImportance(str, Enum):
    MUST_HAVE = "must_have"
    IMPORTANT = "important"
    PREFERRED = "preferred"


class EvidenceLevel(str, Enum):
    STRONG = "strong"
    PARTIAL = "partial"
    NONE = "none"


class RequirementCategory(str, Enum):
    TECHNICAL_SKILLS = "Technical skills"
    PROGRAMMING_LANGUAGES = "Programming languages"
    FRAMEWORKS_LIBRARIES = "Frameworks and libraries"
    DATABASES = "Databases"
    CLOUD_DEVOPS = "Cloud and DevOps"
    AI_ML = "AI/ML knowledge"
    EXPERIENCE = "Experience"
    EDUCATION = "Education"
    RESPONSIBILITIES = "Responsibilities"
    OTHER = "Other relevant qualifications"


# Centralized, configurable weights and scores for calibration
DEFAULT_IMPORTANCE_WEIGHTS: Dict[RequirementImportance, float] = {
    RequirementImportance.MUST_HAVE: 3.0,
    RequirementImportance.IMPORTANT: 2.0,
    RequirementImportance.PREFERRED: 1.0,
}

DEFAULT_EVIDENCE_SCORES: Dict[EvidenceLevel, float] = {
    EvidenceLevel.STRONG: 1.0,
    EvidenceLevel.PARTIAL: 0.5,
    EvidenceLevel.NONE: 0.0,
}


class ScoringConfig(BaseModel):
    """Configurable weights, evidence scores, and retrieval/matching parameters."""

    importance_weights: Dict[RequirementImportance, float] = Field(
        default_factory=lambda: dict(DEFAULT_IMPORTANCE_WEIGHTS)
    )
    evidence_scores: Dict[EvidenceLevel, float] = Field(
        default_factory=lambda: dict(DEFAULT_EVIDENCE_SCORES)
    )
    embedding_model_name: str = "all-MiniLM-L6-v2"
    top_k_evidence: int = Field(default=3, ge=1)
    strong_similarity_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    high_semantic_threshold: float = Field(default=0.72, ge=0.0, le=1.0)
    partial_similarity_threshold: float = Field(default=0.32, ge=0.0, le=1.0)

    def get_weight(self, importance: RequirementImportance | str) -> float:
        try:
            imp = RequirementImportance(importance)
        except ValueError as exc:
            raise ValueError(f"Invalid importance category: {importance!r}") from exc
        if imp not in self.importance_weights:
            raise ValueError(f"Missing weight for importance category: {imp.value!r}")
        weight = self.importance_weights[imp]
        if weight < 0:
            raise ValueError(f"Weight must be non-negative, got {weight}")
        return float(weight)

    def get_evidence_score(self, level: EvidenceLevel | str) -> float:
        try:
            lvl = EvidenceLevel(level)
        except ValueError as exc:
            raise ValueError(f"Invalid evidence level: {level!r}") from exc
        if lvl not in self.evidence_scores:
            raise ValueError(f"Missing score for evidence level: {lvl.value!r}")
        score = self.evidence_scores[lvl]
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"Evidence score must be in [0, 1], got {score}")
        return float(score)


DEFAULT_SCORING_CONFIG = ScoringConfig()


class JDRequirement(BaseModel):
    requirement_id: str
    requirement: str = Field(..., min_length=1)
    category: RequirementCategory = RequirementCategory.OTHER
    importance: RequirementImportance = RequirementImportance.IMPORTANT
    weight: float = Field(..., gt=0)

    @field_validator("requirement")
    @classmethod
    def _strip_requirement(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Requirement text cannot be empty")
        return cleaned


class EvidenceUnit(BaseModel):
    evidence_id: str
    text: str = Field(..., min_length=1)
    section: str = "other"


class RequirementMatch(BaseModel):
    requirement_id: str
    requirement: str
    category: RequirementCategory
    importance: RequirementImportance
    weight: float = Field(..., gt=0)
    evidence_level: EvidenceLevel
    evidence_score: float = Field(..., ge=0.0, le=1.0)
    supporting_evidence: List[EvidenceUnit] = Field(default_factory=list)
    similarity_score: float = Field(default=0.0, ge=0.0, le=1.0)
    explanation: str


class CandidateEvaluation(BaseModel):
    overall_score: float = Field(..., ge=0.0, le=10.0)
    score_interpretation: str = (
        "Weighted evidence coverage out of 10 (not a hiring probability)."
    )
    strongly_matched_requirements: List[str] = Field(default_factory=list)
    partially_matched_requirements: List[str] = Field(default_factory=list)
    missing_evidence_requirements: List[str] = Field(default_factory=list)
    requirement_breakdown: List[RequirementMatch] = Field(default_factory=list)
    supporting_excerpts: List[EvidenceUnit] = Field(default_factory=list)
    explanation: str
    key_strengths: List[str] = Field(default_factory=list)
    areas_requiring_improvement: List[str] = Field(default_factory=list)
