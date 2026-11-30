"""Semantic scoring using sentence-transformers.

Lazily loads a lightweight embedding model (all-MiniLM-L6-v2) on first use.
Provides cosine similarity between resume text and JD text, scaled to 0–10.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy model singleton
# ---------------------------------------------------------------------------
_model = None

def _get_model():
    """Load the sentence-transformer model on first call."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading embedding model (all-MiniLM-L6-v2) …")
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model

def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors."""
    dot = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm == 0:
        return 0.0
    return float(dot / norm)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def calculate_score(data: Dict) -> Tuple[float, Dict]:
    """Score a resume against a JD using semantic similarity.

    1. Encode resume_text and job_description_text with sentence-transformers.
    2. Compute cosine similarity → map to a 0–10 scale.
    3. Keep keyword overlap details as supplementary info.
    """
    resume_text = data.get("resume_text", "")
    jd_text = data.get("job_description_text", "")

    # --- semantic score ---
    if resume_text.strip() and jd_text.strip():
        model = _get_model()
        embeddings = model.encode([resume_text, jd_text], convert_to_numpy=True)
        similarity = _cosine_similarity(embeddings[0], embeddings[1])
        # Cosine similarity is in [-1, 1]; clamp to [0, 1] then scale to 10
        semantic_score = round(max(0.0, similarity) * 10, 2)
    else:
        semantic_score = 0.0

    # --- keyword overlap (supplementary) ---
    resume_kws = set(data.get("resume_keywords", []))
    jd_kws = set(data.get("job_description_keywords", []))
    matched = resume_kws & jd_kws
    missing = jd_kws - resume_kws
    if jd_kws:
        keyword_overlap_ratio = round(len(matched) / len(jd_kws), 2)
    else:
        keyword_overlap_ratio = 0.0

    details = {
        "resume_keyword_count": len(resume_kws),
        "job_description_keyword_count": len(jd_kws),
        "matched_keywords": sorted(matched),
        "missing_keywords": sorted(missing),
        "keyword_overlap_ratio": keyword_overlap_ratio,
    }

    return semantic_score, details
