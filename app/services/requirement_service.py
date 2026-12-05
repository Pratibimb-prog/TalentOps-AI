"""Extract and structure job description requirements."""
from __future__ import annotations

import hashlib
import logging
import re
from typing import Dict, List, Optional, Tuple

from .config import (
    DEFAULT_SCORING_CONFIG,
    JDRequirement,
    RequirementCategory,
    RequirementImportance,
    ScoringConfig,
)

logger = logging.getLogger(__name__)

# Cache: (jd_text_hash, weights_signature) -> List[JDRequirement]
_requirement_cache: Dict[Tuple[str, Tuple[Tuple[str, float], ...]], List[JDRequirement]] = {}

_BULLET_PREFIX_RE = re.compile(r"^[\s•●▪◦‣*\-–—\d.)]+")

_SECTION_IMPORTANCE_PATTERNS: List[Tuple[re.Pattern, RequirementImportance]] = [
    (
        re.compile(
            r"(?i)\b(must[\s-]*have|required|requirements|minimum\s+qualifications|essential|mandatory)\b"
        ),
        RequirementImportance.MUST_HAVE,
    ),
    (
        re.compile(
            r"(?i)\b(preferred|nice[\s-]*to[\s-]*have|bonus|desired|optional|plus|good\s+to\s+have)\b"
        ),
        RequirementImportance.PREFERRED,
    ),
    (
        re.compile(r"(?i)\b(responsibilities|what\s+you['’]?ll\s+do|role|duties|key\s+tasks)\b"),
        RequirementImportance.IMPORTANT,
    ),
]

_INLINE_MUST_RE = re.compile(
    r"(?i)\b(must\s+have|required|mandatory|essential|minimum\s+of|at\s+least\s+\d+|proven\s+experience|strong\s+proficiency)\b"
)
_INLINE_PREFERRED_RE = re.compile(
    r"(?i)\b(preferred|nice\s+to\s+have|bonus|a\s+plus|optional|desired|good\s+to\s+have|advantageous)\b"
)

_NOISE_LINE_RE = re.compile(
    r"(?i)^(about\s+us|company\s+overview|equal\s+opportunity|benefits|perks|compensation|salary|location|job\s+description|overview|who\s+we\s+are)\s*:?$"
)

_CATEGORY_RULES: List[Tuple[RequirementCategory, re.Pattern]] = [
    (
        RequirementCategory.AI_ML,
        re.compile(
            r"(?i)\b(machine\s+learning|deep\s+learning|ai|nlp|natural\s+language|llm|transformers|pytorch|tensorflow|scikit-learn|computer\s+vision|neural|ml)\b"
        ),
    ),
    (
        RequirementCategory.CLOUD_DEVOPS,
        re.compile(
            r"(?i)\b(aws|azure|gcp|google\s+cloud|docker|kubernetes|k8s|terraform|ci/cd|jenkins|github\s+actions|devops|linux|ansible|helm)\b"
        ),
    ),
    (
        RequirementCategory.DATABASES,
        re.compile(
            r"(?i)\b(sql|postgresql|postgres|mysql|mongodb|redis|dynamodb|elasticsearch|oracle|sqlite|snowflake|bigquery|database|databases)\b"
        ),
    ),
    (
        RequirementCategory.FRAMEWORKS_LIBRARIES,
        re.compile(
            r"(?i)\b(django|fastapi|flask|react|angular|vue|next\.?js|node\.?js|express|spring|rails|laravel|pandas|numpy|streamlit|graphql|rest\s+api)\b"
        ),
    ),
    (
        RequirementCategory.PROGRAMMING_LANGUAGES,
        re.compile(
            r"(?i)\b(python|java|javascript|typescript|c\+\+|c#|golang|go\b|rust|ruby|php|scala|kotlin|swift|bash|r\b)\b"
        ),
    ),
    (
        RequirementCategory.EDUCATION,
        re.compile(
            r"(?i)\b(bachelor|master|phd|doctorate|b\.?tech|m\.?tech|b\.?s\.?|m\.?s\.?|degree|university|diploma|certification|certified)\b"
        ),
    ),
    (
        RequirementCategory.EXPERIENCE,
        re.compile(r"(?i)\b(\d+\+?\s*years?|years?\s+of\s+experience|senior|track\s+record)\b"),
    ),
    (
        RequirementCategory.RESPONSIBILITIES,
        re.compile(
            r"(?i)\b(design|build|develop|maintain|collaborate|lead|mentor|architect|deploy|manage|optimize|own|deliver)\b"
        ),
    ),
    (
        RequirementCategory.TECHNICAL_SKILLS,
        re.compile(
            r"(?i)\b(api|microservices|testing|git|agile|architecture|security|performance|debugging|automation|data\s+structures|algorithms)\b"
        ),
    ),
]


def _classify_category(text: str) -> RequirementCategory:
    for category, pattern in _CATEGORY_RULES:
        if pattern.search(text):
            return category
    return RequirementCategory.OTHER


def _detect_section_header(line: str) -> Optional[RequirementImportance]:
    stripped = line.strip().rstrip(":")
    if len(stripped.split()) > 6:
        return None
    for pattern, importance in _SECTION_IMPORTANCE_PATTERNS:
        if pattern.search(stripped):
            return importance
    return None


def _determine_importance(
    text: str, section_importance: RequirementImportance
) -> RequirementImportance:
    if _INLINE_PREFERRED_RE.search(text):
        return RequirementImportance.PREFERRED
    if _INLINE_MUST_RE.search(text):
        return RequirementImportance.MUST_HAVE
    return section_importance


def _split_candidate_units(jd_text: str) -> List[Tuple[str, RequirementImportance]]:
    """Split JD text into (raw_clause, inherited_section_importance) pairs."""
    units: List[Tuple[str, RequirementImportance]] = []
    current_importance = RequirementImportance.IMPORTANT

    for raw_line in jd_text.splitlines():
        line = raw_line.strip()
        if not line or _NOISE_LINE_RE.match(line):
            continue

        header_imp = _detect_section_header(line)
        if header_imp is not None and (line.endswith(":") or len(line.split()) <= 4):
            current_importance = header_imp
            continue

        cleaned = _BULLET_PREFIX_RE.sub("", line).strip()
        if not cleaned:
            continue

        # Handle explicit labelled skill lists like "Skills: Python, Django, Docker"
        label_match = re.match(r"(?i)^(?:skills|technologies|tools|stack)\s*:\s*(.+)$", cleaned)
        if label_match:
            items = [item.strip() for item in re.split(r"[,;]", label_match.group(1)) if item.strip()]
            for item in items:
                units.append((item, current_importance))
            continue

        # Split multi-sentence lines into individual sentences
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", cleaned) if s.strip()]
        for sentence in sentences:
            # Remove trailing period for cleaner display
            clause = sentence.rstrip(".")
            if len(clause.split()) >= 2 or len(clause) >= 3:
                units.append((clause, current_importance))

    return units


def extract_requirements(
    jd_text: str,
    config: ScoringConfig = DEFAULT_SCORING_CONFIG,
) -> List[JDRequirement]:
    """Extract deduplicated, structured requirements from a job description."""
    if not jd_text or not jd_text.strip():
        return []

    jd_hash = hashlib.sha256(jd_text.encode("utf-8", errors="ignore")).hexdigest()
    weights_sig = tuple(sorted((k.value, float(v)) for k, v in config.importance_weights.items()))
    cache_key = (jd_hash, weights_sig)
    if cache_key in _requirement_cache:
        return [req.model_copy() for req in _requirement_cache[cache_key]]

    raw_units = _split_candidate_units(jd_text)
    requirements: List[JDRequirement] = []
    seen_normalized: set[str] = set()

    for idx, (clause, section_imp) in enumerate(raw_units, start=1):
        normalized = re.sub(r"\s+", " ", clause.lower()).strip()
        if not normalized or normalized in seen_normalized:
            continue
        seen_normalized.add(normalized)

        importance = _determine_importance(clause, section_imp)
        category = _classify_category(clause)
        weight = config.get_weight(importance)

        req = JDRequirement(
            requirement_id=f"req_{len(requirements) + 1}",
            requirement=clause,
            category=category,
            importance=importance,
            weight=weight,
        )
        requirements.append(req)

    logger.debug("Extracted %d requirements from JD (%s)", len(requirements), jd_hash[:8])
    _requirement_cache[cache_key] = requirements
    return [req.model_copy() for req in requirements]


def clear_requirement_cache() -> None:
    """Clear the JD requirement extraction cache."""
    _requirement_cache.clear()
