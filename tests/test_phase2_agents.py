"""Tests for Phase 2: Candidate Evaluation Agent, Verification Agent, and LangGraph Orchestrator."""
from __future__ import annotations

import pytest
import httpx

from app.main import app as fastapi_app
from app.agents.orchestrator import run_phase2_workflow
from app.agents.state import VerificationStatus
from app.agents.verification_agent import run_verification_agent
from app.services.db import (
    get_agent_evaluation,
    get_verified_evaluations_for_job,
    init_db,
)


@pytest.mark.asyncio
async def test_phase2_deterministic_scoring_and_verification():
    init_db()
    jd = (
        b"Required Qualifications:\n"
        b"- Python and FastAPI\n"
        b"- PostgreSQL databases\n"
    )
    r_strong = (
        b"Skills:\n"
        b"- Python, FastAPI, PostgreSQL\n"
        b"Projects:\n"
        b"- Built FastAPI REST microservices backed by PostgreSQL databases\n"
    )
    r_weak = (
        b"Experience:\n"
        b"- Graphic designer proficient in Adobe Photoshop\n"
    )

    state1 = await run_phase2_workflow(
        jd_document={"filename": "jd_p2.txt", "content": jd},
        resume_documents=[
            {"filename": "alice_p2.txt", "content": r_strong},
            {"filename": "bob_p2.txt", "content": r_weak},
        ],
    )
    state2 = await run_phase2_workflow(
        jd_document={"filename": "jd_p2.txt", "content": jd},
        resume_documents=[
            {"filename": "alice_p2.txt", "content": r_strong},
            {"filename": "bob_p2.txt", "content": r_weak},
        ],
    )

    assert state1["execution_status"] == "phase2_completed"
    cid_alice, cid_bob = state1["candidate_ids"]

    # Deterministic scores identical across runs
    assert state1["evaluations"][cid_alice]["score"] == state2["evaluations"][cid_alice]["score"]
    assert state1["evaluations"][cid_bob]["score"] == state2["evaluations"][cid_bob]["score"]
    assert state1["evaluations"][cid_alice]["score"] > state1["evaluations"][cid_bob]["score"]

    # Both verified and persisted in PostgreSQL
    assert cid_alice in state1["verified_candidate_ids"]
    assert state1["verification_results"][cid_alice]["status"] == VerificationStatus.VERIFIED.value
    persisted = get_agent_evaluation(f"{state1['job_id']}:{cid_alice}")
    assert persisted is not None
    assert persisted["verification_status"] == VerificationStatus.VERIFIED.value

    verified_for_job = get_verified_evaluations_for_job(state1["job_id"])
    assert any(ev["candidate_id"] == cid_alice for ev in verified_for_job)


@pytest.mark.asyncio
async def test_phase2_llm_explanation_cannot_override_deterministic_score(monkeypatch):
    init_db()
    jd = b"Required:\n- Python and FastAPI\n"
    resume = b"Skills:\n- Python, FastAPI\nProjects:\n- Built FastAPI web service\n"

    # Baseline deterministic score without LLM
    baseline = await run_phase2_workflow(
        jd_document={"filename": "jd.txt", "content": jd},
        resume_documents=[{"filename": "cand.txt", "content": resume}],
        use_llm=False,
    )
    cid = baseline["candidate_ids"][0]
    baseline_score = baseline["evaluations"][cid]["score"]

    # Mock LLM attempting to return an explanation (and even if it mentions another number)
    async def fake_llm(*args, **kwargs):
        return {
            "reply": '{"explanation": "Custom LLM explanation reflecting verified match.", "strengths": ["Python"], "weaknesses": []}',
            "model": "mock-model",
        }

    monkeypatch.setattr("app.agents.llm_helper.chat_with_openrouter", fake_llm)

    with_llm = await run_phase2_workflow(
        jd_document={"filename": "jd.txt", "content": jd},
        resume_documents=[{"filename": "cand.txt", "content": resume}],
        use_llm=True,
    )
    assert with_llm["evaluations"][cid]["score"] == baseline_score
    assert with_llm["evaluations"][cid]["explanation"] == "Custom LLM explanation reflecting verified match."


@pytest.mark.asyncio
async def test_verification_flags_unsupported_claims_and_excludes_from_verified_rankings():
    init_db()
    # Run Phase 2 first to get a persisted eval_id, then tamper with evaluation claims in state
    jd = b"Required:\n- Python\n"
    resume = b"Skills:\n- Excel and Word\n"
    state = await run_phase2_workflow(
        jd_document={"filename": "jd_unverified.txt", "content": jd},
        resume_documents=[{"filename": "unverified_cand.txt", "content": resume}],
    )
    cid = state["candidate_ids"][0]

    # Inject an unsupported skill claim into candidate_profile and a fabricated excerpt into evaluation
    tampered_profile = dict(state["candidate_profiles"][cid])
    tampered_profile["technical_skills"] = ["Kubernetes", "Rust"]

    tampered_eval = dict(state["evaluations"][cid])
    tampered_eval["details"] = {
        **tampered_eval["details"],
        "requirement_breakdown": [
            {
                "requirement": "Python",
                "evidence_level": "strong",
                "supporting_evidence": [{"evidence_id": "fake", "text": "10 years of Python kernel dev", "section": "experience"}],
            }
        ],
    }

    ver_out = await run_verification_agent(
        {
            "candidate_profiles": {cid: tampered_profile},
            "evaluations": {cid: tampered_eval},
            "errors": [],
        }
    )

    ver_result = ver_out["verification_results"][cid]
    assert ver_result["status"] == VerificationStatus.REQUIRES_REVIEW.value
    assert ver_result["eligible_for_verified_ranking"] is False
    assert cid not in ver_out["verified_candidate_ids"]
    assert len(ver_result["flags"]) >= 2

    # Excluded from verified PostgreSQL query
    verified_list = get_verified_evaluations_for_job(state["job_id"])
    assert all(ev["candidate_id"] != cid for ev in verified_list)


@pytest.mark.asyncio
async def test_phase2_conditional_stop_on_no_valid_resumes():
    state = await run_phase2_workflow(
        jd_document={"filename": "jd.txt", "content": b"Required:\n- Python"},
        resume_documents=[{"filename": "empty.txt", "content": b""}],
    )
    assert state["execution_status"] == "failed_no_valid_resumes"
    assert not state.get("evaluations")
    assert not state.get("verified_candidate_ids")


@pytest.mark.asyncio
async def test_agents_evaluate_endpoint():
    init_db()
    transport = httpx.ASGITransport(app=fastapi_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        jd = ("jd.txt", b"Required:\n- Python and FastAPI\n", "text/plain")
        r1 = ("alice.txt", b"Skills:\n- Python, FastAPI\nProjects:\n- Built FastAPI backend", "text/plain")
        resp = await client.post("/agents/evaluate", files=[("resume", r1), ("job_description", jd)])
        assert resp.status_code == 200
        body = resp.json()
        assert body["execution_status"] == "phase2_completed"
        assert len(body["verified_candidate_ids"]) == 1
        cid = body["verified_candidate_ids"][0]
        assert body["evaluations"][cid]["score"] > 0
        assert body["verification_results"][cid]["status"] == "verified"
