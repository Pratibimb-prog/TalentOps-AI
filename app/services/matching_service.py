"""Match JD requirements against verifiable resume evidence units."""
from __future__ import annotations

import hashlib
import logging
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import (
    DEFAULT_SCORING_CONFIG,
    EvidenceLevel,
    EvidenceUnit,
    JDRequirement,
    RequirementMatch,
    ScoringConfig,
)

logger = logging.getLogger(__name__)

# Lazy model singleton and embedding cache
_models: Dict[str, object] = {}
_embedding_cache: Dict[Tuple[str, str], np.ndarray] = {}

_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "of", "on", "or", "that", "the", "to", "was",
    "were", "will", "with", "we", "you", "your", "our", "their", "this",
    "ability", "able", "looking", "seeking", "hiring", "candidate", "strong",
    "good", "excellent", "experience", "experienced", "knowledge", "skills",
    "skill", "familiarity", "proficiency", "proficient", "understanding",
    "working", "using", "use", "work", "years", "year", "minimum", "must",
    "required", "preferred", "plus", "nice", "bonus", "expertise", "background",
}


_DEFAULT_MODEL_CACHE_DIR = Path(__file__).resolve().parents[2] / "models"


def _get_model_cache_dir() -> Path:
    cache_dir = Path(os.getenv("SENTENCE_TRANSFORMER_CACHE_DIR", str(_DEFAULT_MODEL_CACHE_DIR)))
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _get_model(model_name: str):
    if model_name not in _models:
        from sentence_transformers import SentenceTransformer

        cache_dir = _get_model_cache_dir()
        logger.info("Loading embedding model (%s) into %s...", model_name, cache_dir)
        _models[model_name] = SentenceTransformer(model_name, cache_folder=str(cache_dir))
    return _models[model_name]


def _encode_texts(texts: Sequence[str], model_name: str) -> np.ndarray:
    """Encode texts using SentenceTransformer with an in-memory embedding cache."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    missing_indices: List[int] = []
    missing_texts: List[str] = []
    hashes: List[str] = []

    for idx, text in enumerate(texts):
        h = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()
        hashes.append(h)
        if (model_name, h) not in _embedding_cache:
            missing_indices.append(idx)
            missing_texts.append(text)

    if missing_texts:
        model = _get_model(model_name)
        new_embeddings = model.encode(missing_texts, convert_to_numpy=True)
        for idx, emb in zip(missing_indices, new_embeddings):
            _embedding_cache[(model_name, hashes[idx])] = np.asarray(emb, dtype=np.float32)

    return np.vstack([_embedding_cache[(model_name, h)] for h in hashes])


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    dot = float(np.dot(a, b))
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    if norm == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / norm))


def _extract_core_terms(text: str) -> List[str]:
    tokens = re.findall(r"[a-zA-Z0-9+#./-]+", text.lower())
    return [t.strip("./-") for t in tokens if len(t) >= 2 and t not in _STOP_WORDS]


def _term_coverage(requirement_text: str, evidence_texts: Sequence[str]) -> float:
    core_terms = _extract_core_terms(requirement_text)
    if not core_terms:
        return 0.0
    combined_evidence = " ".join(evidence_texts).lower()
    evidence_tokens = set(_extract_core_terms(combined_evidence))
    matched_count = 0
    for term in core_terms:
        if term in evidence_tokens or (len(term) >= 3 and term in combined_evidence):
            matched_count += 1
    return matched_count / len(core_terms)


def verify_supporting_evidence(
    evidence_units: Sequence[EvidenceUnit],
    resume_text: str,
) -> List[EvidenceUnit]:
    """Verify programmatically that supporting evidence quotes exist verbatim in resume_text."""
    if not resume_text:
        return []
    verified: List[EvidenceUnit] = []
    for unit in evidence_units:
        if unit.text and unit.text in resume_text:
            verified.append(unit)
        else:
            logger.warning("Rejected unverifiable evidence unit: %r", unit.text)
    return verified


def classify_evidence_level(
    requirement_text: str,
    ranked_pairs: Sequence[Tuple[EvidenceUnit, float]],
    resume_text: str,
    config: ScoringConfig = DEFAULT_SCORING_CONFIG,
) -> Tuple[EvidenceLevel, List[EvidenceUnit], float, str]:
    """Classify evidence level using retrieval similarity, term coverage, and verification.

    Never relies on a single fixed cosine similarity threshold alone, and never
    classifies unverifiable evidence as strong.
    """
    verified_pairs = [
        (unit, sim)
        for unit, sim in ranked_pairs
        if unit.text and unit.text in resume_text
    ]

    if not verified_pairs:
        return (
            EvidenceLevel.NONE,
            [],
            0.0,
            "Evidence not found in the resume.",
        )

    top_unit, top_sim = verified_pairs[0]
    top_texts = [u.text for u, _ in verified_pairs]
    top_coverage = _term_coverage(requirement_text, [top_unit.text])
    combined_coverage = _term_coverage(requirement_text, top_texts)
    corroborating_count = sum(1 for _, s in verified_pairs if s >= config.partial_similarity_threshold)

    # Strong evidence requires verified text plus multi-signal support:
    # 1) solid semantic match + core term overlap, OR
    # 2) very high semantic equivalence (paraphrased responsibility/skill), OR
    # 3) high explicit term coverage with reasonable semantic alignment.
    is_strong = (
        (top_sim >= config.strong_similarity_threshold and top_coverage >= 0.5)
        or (top_sim >= config.high_semantic_threshold)
        or (top_coverage >= 0.8 and top_sim >= 0.35)
        or (combined_coverage >= 0.8 and corroborating_count >= 2 and top_sim >= 0.40)
    )

    if is_strong:
        supporting = [
            u for u, s in verified_pairs
            if s >= config.partial_similarity_threshold or _term_coverage(requirement_text, [u.text]) >= 0.5
        ] or [top_unit]
        sections = ", ".join(dict.fromkeys(u.section for u in supporting))
        explanation = (
            f"Demonstrated in resume ({sections}) with supporting evidence "
            f"(similarity {top_sim:.2f}, term coverage {top_coverage:.0%})."
        )
        return EvidenceLevel.STRONG, supporting, round(top_sim, 4), explanation

    # Partial evidence: related or incomplete evidence exists
    is_partial = (
        top_sim >= config.partial_similarity_threshold
        or (combined_coverage > 0.0 and top_sim >= 0.20)
    )

    if is_partial:
        supporting = [
            u for u, s in verified_pairs
            if s >= 0.20 or _term_coverage(requirement_text, [u.text]) > 0.0
        ] or [top_unit]
        sections = ", ".join(dict.fromkeys(u.section for u in supporting))
        explanation = (
            f"Partially demonstrated in resume ({sections}); related or incomplete evidence found "
            f"(similarity {top_sim:.2f}, term coverage {combined_coverage:.0%})."
        )
        return EvidenceLevel.PARTIAL, supporting, round(top_sim, 4), explanation

    return (
        EvidenceLevel.NONE,
        [],
        round(top_sim, 4),
        "Evidence not found in the resume.",
    )


def match_requirements_to_evidence(
    requirements: Sequence[JDRequirement],
    evidence_units: Sequence[EvidenceUnit],
    resume_text: str,
    config: ScoringConfig = DEFAULT_SCORING_CONFIG,
) -> List[RequirementMatch]:
    """Match every JD requirement against the candidate's verified resume evidence units."""
    if not requirements:
        return []

    verified_units = verify_supporting_evidence(evidence_units, resume_text)

    if not verified_units:
        return [
            RequirementMatch(
                requirement_id=req.requirement_id,
                requirement=req.requirement,
                category=req.category,
                importance=req.importance,
                weight=req.weight,
                evidence_level=EvidenceLevel.NONE,
                evidence_score=config.get_evidence_score(EvidenceLevel.NONE),
                supporting_evidence=[],
                similarity_score=0.0,
                explanation="Evidence not found in the resume.",
            )
            for req in requirements
        ]

    req_texts = [req.requirement for req in requirements]
    ev_texts = [ev.text for ev in verified_units]

    req_embeddings = _encode_texts(req_texts, config.embedding_model_name)
    ev_embeddings = _encode_texts(ev_texts, config.embedding_model_name)

    matches: List[RequirementMatch] = []
    for req_idx, req in enumerate(requirements):
        req_emb = req_embeddings[req_idx]
        scored_units: List[Tuple[EvidenceUnit, float]] = [
            (verified_units[ev_idx], _cosine_similarity(req_emb, ev_embeddings[ev_idx]))
            for ev_idx in range(len(verified_units))
        ]
        scored_units.sort(key=lambda item: item[1], reverse=True)
        top_k = scored_units[: config.top_k_evidence]

        level, supporting, sim_score, explanation = classify_evidence_level(
            requirement_text=req.requirement,
            ranked_pairs=top_k,
            resume_text=resume_text,
            config=config,
        )

        matches.append(
            RequirementMatch(
                requirement_id=req.requirement_id,
                requirement=req.requirement,
                category=req.category,
                importance=req.importance,
                weight=req.weight,
                evidence_level=level,
                evidence_score=config.get_evidence_score(level),
                supporting_evidence=supporting,
                similarity_score=sim_score,
                explanation=explanation,
            )
        )

    return matches


def clear_embedding_cache() -> None:
    """Clear cached text embeddings."""
    _embedding_cache.clear()
