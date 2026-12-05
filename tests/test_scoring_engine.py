"""Unit and integration tests for requirement-level matching, deterministic scoring, and reliability."""
from __future__ import annotations

import pytest
import httpx

from app.main import app as fastapi_app
from app.services.analysis import cached_results
from app.services.config import (
    EvidenceLevel,
    EvidenceUnit,
    JDRequirement,
    RequirementCategory,
    RequirementImportance,
    RequirementMatch,
    ScoringConfig,
)
from app.services.evidence_service import clear_evidence_cache, extract_evidence
from app.services.matching_service import (
    classify_evidence_level,
    clear_embedding_cache,
    match_requirements_to_evidence,
)
from app.services.requirement_service import clear_requirement_cache, extract_requirements
from app.services.scoring import calculate_score, compute_weighted_score


def _make_match(
    req_id: str,
    importance: RequirementImportance,
    evidence_level: EvidenceLevel,
    config: ScoringConfig | None = None,
) -> RequirementMatch:
    cfg = config or ScoringConfig()
    return RequirementMatch(
        requirement_id=req_id,
        requirement=f"Requirement {req_id}",
        category=RequirementCategory.TECHNICAL_SKILLS,
        importance=importance,
        weight=cfg.get_weight(importance),
        evidence_level=evidence_level,
        evidence_score=cfg.get_evidence_score(evidence_level),
        supporting_evidence=[],
        similarity_score=1.0 if evidence_level == EvidenceLevel.STRONG else 0.4,
        explanation="Test match",
    )


# ---------------------------------------------------------------------------
# 1. Deterministic Scoring Tests
# ---------------------------------------------------------------------------


def test_scoring_all_strong():
    matches = [
        _make_match("r1", RequirementImportance.MUST_HAVE, EvidenceLevel.STRONG),
        _make_match("r2", RequirementImportance.IMPORTANT, EvidenceLevel.STRONG),
        _make_match("r3", RequirementImportance.PREFERRED, EvidenceLevel.STRONG),
    ]
    assert compute_weighted_score(matches) == 10.0


def test_scoring_all_partial():
    matches = [
        _make_match("r1", RequirementImportance.MUST_HAVE, EvidenceLevel.PARTIAL),
        _make_match("r2", RequirementImportance.IMPORTANT, EvidenceLevel.PARTIAL),
        _make_match("r3", RequirementImportance.PREFERRED, EvidenceLevel.PARTIAL),
    ]
    assert compute_weighted_score(matches) == 5.0


def test_scoring_none_matched():
    matches = [
        _make_match("r1", RequirementImportance.MUST_HAVE, EvidenceLevel.NONE),
        _make_match("r2", RequirementImportance.IMPORTANT, EvidenceLevel.NONE),
    ]
    assert compute_weighted_score(matches) == 0.0


def test_scoring_mixed_evidence_levels():
    # weights: 3 (strong=1.0) + 2 (partial=0.5) + 1 (none=0.0) = 4.0 / 6.0 * 10 = 6.67
    matches = [
        _make_match("r1", RequirementImportance.MUST_HAVE, EvidenceLevel.STRONG),
        _make_match("r2", RequirementImportance.IMPORTANT, EvidenceLevel.PARTIAL),
        _make_match("r3", RequirementImportance.PREFERRED, EvidenceLevel.NONE),
    ]
    assert compute_weighted_score(matches) == pytest.approx(6.67, abs=0.01)


def test_scoring_custom_importance_weights():
    custom_cfg = ScoringConfig(
        importance_weights={
            RequirementImportance.MUST_HAVE: 5.0,
            RequirementImportance.IMPORTANT: 2.0,
            RequirementImportance.PREFERRED: 1.0,
        }
    )
    # 5*1.0 + 2*0.0 = 5.0 / 7.0 * 10 = 7.14
    matches = [
        _make_match("r1", RequirementImportance.MUST_HAVE, EvidenceLevel.STRONG, custom_cfg),
        _make_match("r2", RequirementImportance.IMPORTANT, EvidenceLevel.NONE, custom_cfg),
    ]
    assert compute_weighted_score(matches, config=custom_cfg) == pytest.approx(7.14, abs=0.01)


def test_scoring_empty_requirements():
    assert compute_weighted_score([]) == 0.0
    score, details = calculate_score({"resume_text": "Python developer", "job_description_text": ""})
    assert score == 0.0
    assert details["overall_score"] == 0.0


def test_scoring_invalid_inputs_raise_value_error():
    with pytest.raises(ValueError):
        ScoringConfig().get_weight("nonexistent_importance")
    with pytest.raises(ValueError):
        ScoringConfig().get_evidence_score("invalid_level")
    with pytest.raises(ValueError):
        calculate_score("not-a-dict")  # type: ignore[arg-type]
    with pytest.raises(Exception):
        compute_weighted_score([{"importance": "bogus", "evidence_level": "strong"}])  # type: ignore[list-item]


# ---------------------------------------------------------------------------
# 2. Requirement Extraction & Matching Tests
# ---------------------------------------------------------------------------


def test_requirement_deduplication_and_importance():
    jd = """
    Required Qualifications:
    - Python programming
    - Python programming
    - PostgreSQL database design

    Preferred:
    - Docker and Kubernetes
    """
    reqs = extract_requirements(jd)
    req_texts = [r.requirement for r in reqs]
    assert req_texts.count("Python programming") == 1
    assert len(reqs) == 3
    by_text = {r.requirement: r for r in reqs}
    assert by_text["Python programming"].importance == RequirementImportance.MUST_HAVE
    assert by_text["Docker and Kubernetes"].importance == RequirementImportance.PREFERRED


def test_matching_exact_and_semantic_and_missing():
    jd = """
    Required:
    - Python backend development
    - Build RESTful APIs
    - Kubernetes cluster administration
    """
    resume = """
    Experience:
    - Senior Python backend engineer working on scalable services
    - Designed and maintained RESTful web APIs for customer billing
    """
    reqs = extract_requirements(jd)
    evs = extract_evidence(resume)
    matches = match_requirements_to_evidence(reqs, evs, resume)
    by_req = {m.requirement: m for m in matches}

    assert by_req["Python backend development"].evidence_level == EvidenceLevel.STRONG
    assert by_req["Build RESTful APIs"].evidence_level == EvidenceLevel.STRONG
    assert by_req["Kubernetes cluster administration"].evidence_level == EvidenceLevel.NONE
    assert "Evidence not found in the resume" in by_req["Kubernetes cluster administration"].explanation


def test_matching_related_but_insufficient_evidence_is_partial():
    jd = """
    Required:
    - Kubernetes, Terraform, and AWS EKS production orchestration
    """
    resume = """
    Skills:
    - Docker
    Experience:
    - Containerized a local Flask service with Docker
    """
    reqs = extract_requirements(jd)
    evs = extract_evidence(resume)
    matches = match_requirements_to_evidence(reqs, evs, resume)
    assert len(matches) == 1
    assert matches[0].evidence_level in (EvidenceLevel.PARTIAL, EvidenceLevel.NONE)
    assert matches[0].evidence_level != EvidenceLevel.STRONG


def test_matching_evidence_in_project_descriptions_and_multiple_units():
    jd = """
    Required:
    - FastAPI microservices
    """
    resume = """
    Skills:
    - Git, Linux

    Projects:
    - Built FastAPI microservices for real-time resume screening
    - Deployed FastAPI microservices with automated integration tests
    """
    reqs = extract_requirements(jd)
    evs = extract_evidence(resume)
    matches = match_requirements_to_evidence(reqs, evs, resume)
    m = matches[0]
    assert m.evidence_level == EvidenceLevel.STRONG
    assert len(m.supporting_evidence) >= 2
    assert all(ev.section == "projects" for ev in m.supporting_evidence)


# ---------------------------------------------------------------------------
# 3. Reliability & Verification Tests
# ---------------------------------------------------------------------------


def test_repeated_analysis_produces_identical_score():
    data = {
        "resume_text": "Skills:\n- Python, FastAPI, PostgreSQL\nExperience:\n- Built REST APIs with FastAPI",
        "job_description_text": "Required:\n- Python and FastAPI\n- PostgreSQL",
        "resume_keywords": ["python", "fastapi", "postgresql"],
        "job_description_keywords": ["python", "fastapi", "postgresql"],
    }
    score1, details1 = calculate_score(data)
    score2, details2 = calculate_score(data)
    assert score1 == score2
    assert details1["requirement_breakdown"] == details2["requirement_breakdown"]


def test_unverifiable_evidence_cannot_produce_strong_classification():
    resume_text = "Skills:\n- Microsoft Excel and Word"
    fabricated_unit = EvidenceUnit(
        evidence_id="fake_1",
        text="10 years of Rust and Kubernetes kernel engineering",
        section="experience",
    )
    level, supporting, sim, explanation = classify_evidence_level(
        requirement_text="Rust and Kubernetes engineering",
        ranked_pairs=[(fabricated_unit, 0.99)],
        resume_text=resume_text,
    )
    assert level == EvidenceLevel.NONE
    assert supporting == []
    assert "Evidence not found in the resume" in explanation


def test_candidate_independence_and_evaluation_fields():
    jd = "Required:\n- Python and Django\n- PostgreSQL"
    strong_data = {
        "resume_text": "Skills:\n- Python, Django, PostgreSQL\nExperience:\n- Built Django apps backed by PostgreSQL",
        "job_description_text": jd,
    }
    weak_data = {
        "resume_text": "Experience:\n- Retail store cashier and inventory clerk",
        "job_description_text": jd,
    }

    s_weak_before, _ = calculate_score(weak_data)
    s_strong, d_strong = calculate_score(strong_data)
    s_weak_after, d_weak = calculate_score(weak_data)

    assert s_weak_before == s_weak_after
    assert s_strong > s_weak_after
    assert d_strong["key_strengths"]
    assert d_weak["areas_requiring_improvement"]
    assert any("Evidence not found in the resume" in msg for msg in d_weak["areas_requiring_improvement"])


@pytest.mark.asyncio
async def test_api_multi_candidate_evaluation_end_to_end():
    cached_results.clear()
    clear_requirement_cache()
    clear_evidence_cache()
    clear_embedding_cache()

    transport = httpx.ASGITransport(app=fastapi_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        r1 = ("alice.txt", b"Skills:\n- Python, FastAPI, PostgreSQL\nProjects:\n- Built FastAPI REST APIs with PostgreSQL", "text/plain")
        r2 = ("bob.txt", b"Experience:\n- Graphic designer using Photoshop and Illustrator", "text/plain")
        jd = ("jd.txt", b"Required:\n- Python and FastAPI\n- PostgreSQL databases", "text/plain")

        upload = await client.post("/upload", files=[("resume", r1), ("resume", r2), ("job_description", jd)])
        assert upload.status_code == 200
        ids = [a["analysis_id"] for a in upload.json()["analyses"]]

        resp = await client.post("/score-all", json={"analysis_ids": ids})
        assert resp.status_code == 200
        scores = resp.json()["scores"]
        assert scores[0]["score"] > scores[1]["score"]
        assert "requirement_breakdown" in scores[0]["details"]
        assert "supporting_excerpts" in scores[0]["details"]
