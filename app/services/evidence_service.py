"""Extract verifiable evidence units from candidate resumes."""
from __future__ import annotations

import hashlib
import logging
import re
from typing import Dict, List, Optional, Tuple

from .config import EvidenceUnit

logger = logging.getLogger(__name__)

# Cache: resume_text_hash -> List[EvidenceUnit]
_evidence_cache: Dict[str, List[EvidenceUnit]] = {}

_SECTION_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("skills", re.compile(r"(?i)^(technical\s+)?(skills|core\s+competencies|technologies|tech\s+stack)\s*:?$")),
    ("projects", re.compile(r"(?i)^(personal\s+|key\s+|academic\s+)?projects?\s*:?$")),
    ("experience", re.compile(r"(?i)^(work\s+|professional\s+)?(experience|employment(\s+history)?|career\s+history)\s*:?$")),
    ("education", re.compile(r"(?i)^(education|academic\s+background|qualifications)\s*:?$")),
    ("certifications", re.compile(r"(?i)^(certifications?|licenses?|awards?)\s*:?$")),
    ("summary", re.compile(r"(?i)^(summary|profile|objective|about(\s+me)?)\s*:?$")),
]

_BULLET_PREFIX_RE = re.compile(r"^[\s•●▪◦‣*\-–—]+")


def _detect_section(line: str) -> Optional[str]:
    cleaned = line.strip()
    if len(cleaned.split()) > 5:
        return None
    for section_name, pattern in _SECTION_PATTERNS:
        if pattern.match(cleaned):
            return section_name
    return None


def extract_evidence(resume_text: str) -> List[EvidenceUnit]:
    """Split resume text into verifiable evidence units with source sections.

    Every returned EvidenceUnit.text is guaranteed to be a verbatim substring
    of ``resume_text`` so it can be programmatically verified.
    """
    if not resume_text or not resume_text.strip():
        return []

    resume_hash = hashlib.sha256(resume_text.encode("utf-8", errors="ignore")).hexdigest()
    if resume_hash in _evidence_cache:
        return [unit.model_copy() for unit in _evidence_cache[resume_hash]]

    units: List[EvidenceUnit] = []
    seen: set[Tuple[str, str]] = set()
    current_section = "other"

    for raw_line in resume_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue

        detected = _detect_section(stripped)
        if detected is not None:
            current_section = detected
            continue

        # Strip leading bullet characters while keeping a verbatim substring of raw_line
        cleaned = _BULLET_PREFIX_RE.sub("", stripped).strip()
        if not cleaned:
            continue

        # Split long paragraphs into sentences, keeping verbatim substrings
        if len(cleaned) > 180 and ". " in cleaned:
            segments = [seg.strip() for seg in re.split(r"(?<=[.!?])\s+", cleaned) if seg.strip()]
        else:
            segments = [cleaned]

        for seg in segments:
            if len(seg) < 2:
                continue
            key = (current_section, seg)
            if key in seen:
                continue
            seen.add(key)
            units.append(
                EvidenceUnit(
                    evidence_id=f"ev_{len(units) + 1}",
                    text=seg,
                    section=current_section,
                )
            )

    logger.debug("Extracted %d evidence units from resume (%s)", len(units), resume_hash[:8])
    _evidence_cache[resume_hash] = units
    return [unit.model_copy() for unit in units]


def clear_evidence_cache() -> None:
    """Clear the resume evidence extraction cache."""
    _evidence_cache.clear()


def extract_numbered_lines(text: str) -> List[Dict[str, object]]:
    """Return 1-based line records with detected section for grounded LLM citations."""
    if not text or not text.strip():
        return []
    records: List[Dict[str, object]] = []
    current_section = "other"
    for line_num, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        detected = _detect_section(stripped)
        if detected is not None:
            current_section = detected
        records.append({
            "line": line_num,
            "section": current_section,
            "text": stripped,
        })
    return records
