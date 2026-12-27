"""Reusable tools for the Job Analysis Agent, wrapping existing services."""
from __future__ import annotations

import re
from typing import Dict, List, Optional

from ..agents.state import JobProfile
from ..services.analysis import extract_text_from_bytes
from ..services.config import JDRequirement
from ..services.db import get_job_profile, save_job_profile
from ..services.requirement_service import extract_requirements as _service_extract_requirements

_SKILL_ALIASES: Dict[str, str] = {
    "py": "Python",
    "python": "Python",
    "python3": "Python",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "dl": "Deep Learning",
    "deep learning": "Deep Learning",
    "ai": "AI",
    "nlp": "NLP",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "react": "React",
    "reactjs": "React",
    "next.js": "Next.js",
    "nextjs": "Next.js",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "docker": "Docker",
    "aws": "AWS",
    "gcp": "GCP",
    "azure": "Azure",
    "sql": "SQL",
    "mongodb": "MongoDB",
    "redis": "Redis",
    "git": "Git",
    "ci/cd": "CI/CD",
    "rest api": "REST API",
    "rest apis": "REST API",
    "graphql": "GraphQL",
}


def extract_jd_text(content: bytes, filename: str = "") -> str:
    """Extract raw text from an uploaded job description file."""
    return extract_text_from_bytes(content, filename)


def extract_requirements(jd_text: str) -> List[JDRequirement]:
    """Extract structured, deduplicated requirements from job description text."""
    return _service_extract_requirements(jd_text)


def normalize_skills(skills: List[str]) -> List[str]:
    """Normalize skill names using canonical aliases and remove duplicates."""
    seen: set[str] = set()
    normalized: List[str] = []
    for raw in skills:
        cleaned = re.sub(r"\s+", " ", raw.strip()).strip(".,;:")
        if not cleaned:
            continue
        canonical = _SKILL_ALIASES.get(cleaned.lower(), cleaned)
        key = canonical.lower()
        if key not in seen:
            seen.add(key)
            normalized.append(canonical)
    return normalized


def save_job_requirements(profile: JobProfile) -> None:
    """Persist a structured JobProfile in PostgreSQL."""
    save_job_profile(profile.model_dump(mode="json"))


def get_job_requirements(job_id: str) -> Optional[JobProfile]:
    """Retrieve a persisted JobProfile by job_id."""
    raw = get_job_profile(job_id)
    if not raw:
        return None
    return JobProfile.model_validate(raw)
