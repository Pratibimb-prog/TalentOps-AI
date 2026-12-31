"""Tests for Phase 1: Job Analysis Agent, Resume Analysis Agent, and LangGraph Orchestrator."""
from __future__ import annotations

import uuid
import pytest
import httpx

from app.main import app as fastapi_app
from app.agents.llm_helper import extract_structured_with_llm
from app.agents.orchestrator import run_phase1_workflow
from app.agents.prompts import JOB_ANALYSIS_SYSTEM_PROMPT, RESUME_ANALYSIS_SYSTEM_PROMPT
from app.agents.state import ConfidenceLevel, JobProfile
from app.services.db import init_db
from app.tools.job_tools import get_job_requirements, normalize_skills
from app.tools.resume_tools import retrieve_candidate_profile


def test_normalize_skills_aliases_and_deduplication():
    result = normalize_skills(["py", "Python", "postgres", "PostgreSQL", "k8s", "FastAPI", "py"])
    assert result == ["Python", "PostgreSQL", "Kubernetes", "FastAPI"]


def test_prompts_include_untrusted_input_guard():
    assert "untrusted data" in JOB_ANALYSIS_SYSTEM_PROMPT.lower()
    assert "untrusted data" in RESUME_ANALYSIS_SYSTEM_PROMPT.lower()


@pytest.mark.asyncio
async def test_phase1_workflow_jd_and_multiple_resumes():
    init_db()
    jd_bytes = (
        b"Required Qualifications:\n"
        b"- Python and FastAPI\n"
        b"- PostgreSQL database\n"
        b"Preferred:\n"
        b"- Docker and Kubernetes\n"
    )
    r1_bytes = (
        b"Location: Bengaluru\n"
        b"Education:\n"
        b"- B.Tech in Computer Science, 2021\n"
        b"Skills:\n"
        b"- Python, FastAPI, PostgreSQL\n"
        b"Experience:\n"
        b"- 3 years of experience building FastAPI microservices\n"
        b"- Software Engineering Intern at Acme Corp\n"
        b"Projects:\n"
        b"- Built resume screening backend with PostgreSQL\n"
    )
    r2_bytes = (
        b"Skills:\n"
        b"- Docker, Kubernetes\n"
        b"Certifications:\n"
        b"- Certified Kubernetes Administrator\n"
    )

    state = await run_phase1_workflow(
        jd_document={"filename": "backend_jd.txt", "content": jd_bytes},
        resume_documents=[
            {"filename": "alice_phase1.txt", "content": r1_bytes},
            {"filename": "bob_phase1.txt", "content": r2_bytes},
        ],
    )

    assert state["execution_status"] == "phase1_completed"
    assert state["job_id"].startswith("job_")
    assert len(state["job_requirements"]) >= 3

    job_profile = get_job_requirements(state["job_id"])
    assert job_profile is not None
    assert len(job_profile.mandatory_qualifications) >= 2

    assert len(state["candidate_ids"]) == 2
    alice_id = state["candidate_ids"][0]
    alice = retrieve_candidate_profile(candidate_id=alice_id)
    assert alice is not None
    assert alice.candidate_name == "alice_phase1.txt"
    assert "Python" in alice.technical_skills
    assert "FastAPI" in alice.technical_skills
    assert "PostgreSQL" in alice.technical_skills
    assert alice.estimated_experience_years == 3.0
    assert len(alice.internships) >= 1
    assert len(alice.work_experience) >= 1
    assert len(alice.projects) >= 1
    assert alice.confidence == ConfidenceLevel.HIGH
    # Skills are paired with verbatim supporting evidence
    py_ev = next(s for s in alice.skills_with_evidence if s.normalized_skill == "Python")
    assert py_ev.supporting_evidence


@pytest.mark.asyncio
async def test_phase1_skips_reprocessing_unchanged_resume(monkeypatch):
    init_db()
    unique_token = uuid.uuid4().hex
    unique_resume = f"Skills:\n- Python, Redis, Docker\nProjects:\n- Unique cache test project {unique_token}\n".encode()
    jd = b"Required:\n- Python\n"

    # First run parses and persists
    state1 = await run_phase1_workflow(
        jd_document={"filename": "jd.txt", "content": jd},
        resume_documents=[{"filename": "cached_cand.txt", "content": unique_resume}],
    )
    cid = state1["candidate_ids"][0]
    assert state1["candidate_profiles"][cid]["cached_hit"] is False

    # Second run with identical resume must hit DB cache without calling extract_resume_text
    def fail_if_called(*args, **kwargs):
        raise AssertionError("extract_resume_text should not be called for unchanged resume")

    monkeypatch.setattr("app.agents.resume_analysis_agent.extract_resume_text", fail_if_called)

    state2 = await run_phase1_workflow(
        jd_document={"filename": "jd.txt", "content": jd},
        resume_documents=[{"filename": "cached_cand.txt", "content": unique_resume}],
    )
    assert state2["candidate_profiles"][cid]["cached_hit"] is True


@pytest.mark.asyncio
async def test_phase1_stops_when_jd_extraction_fails():
    state = await run_phase1_workflow(
        jd_document={"filename": "empty.txt", "content": b""},
        resume_documents=[{"filename": "alice.txt", "content": b"Python developer"}],
    )
    assert state["execution_status"] == "failed_jd_extraction"
    assert not state.get("candidate_ids")
    assert len(state["errors"]) >= 1


@pytest.mark.asyncio
async def test_phase1_continues_when_one_resume_fails():
    init_db()
    state = await run_phase1_workflow(
        jd_document={"filename": "jd.txt", "content": b"Required:\n- Python"},
        resume_documents=[
            {"filename": "broken.txt", "content": b""},
            {"filename": "valid_cand.txt", "content": b"Skills:\n- Python, FastAPI"},
        ],
    )
    assert state["execution_status"] == "phase1_completed"
    assert len(state["candidate_ids"]) == 1
    assert any(e.get("candidate") == "broken.txt" for e in state["errors"])


@pytest.mark.asyncio
async def test_invalid_llm_output_is_handled_safely(monkeypatch):
    async def fake_malformed_llm(*args, **kwargs):
        return {"reply": "Sure! Here is invalid json: {{{ not valid", "model": "mock"}

    monkeypatch.setattr("app.agents.llm_helper.chat_with_openrouter", fake_malformed_llm)

    parsed = await extract_structured_with_llm(
        system_prompt=JOB_ANALYSIS_SYSTEM_PROMPT,
        document_text="Python developer",
        schema=JobProfile,
    )
    assert parsed is None

    # Full workflow with use_llm=True still succeeds via deterministic fallback
    init_db()
    state = await run_phase1_workflow(
        jd_document={"filename": "jd.txt", "content": b"Required:\n- Python and SQL"},
        resume_documents=[{"filename": "cand.txt", "content": b"Skills:\n- Python, SQL"}],
        use_llm=True,
    )
    assert state["execution_status"] == "phase1_completed"
    assert len(state["candidate_ids"]) == 1


@pytest.mark.asyncio
async def test_agents_analyze_endpoint():
    init_db()
    transport = httpx.ASGITransport(app=fastapi_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        jd = ("jd.txt", b"Required:\n- Python and FastAPI\n", "text/plain")
        r1 = ("cand1.txt", b"Skills:\n- Python, FastAPI\nProjects:\n- Built FastAPI service", "text/plain")
        resp = await client.post("/agents/analyze", files=[("resume", r1), ("job_description", jd)])
        assert resp.status_code == 200
        body = resp.json()
        assert body["execution_status"] == "phase1_completed"
        assert body["job_id"].startswith("job_")
        assert len(body["candidate_ids"]) == 1
