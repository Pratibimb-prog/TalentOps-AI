"""Tests for Phase 3: Recruitment Recommendation Agent, Chat Tool-Calling Trace, and Endpoints."""
from __future__ import annotations

import json
import pytest
import httpx

from app.main import app as fastapi_app
from app.agents.orchestrator import run_phase3_workflow
from app.services.db import init_db
from app.tools.recommendation_tools import load_recommendation


@pytest.mark.asyncio
async def test_phase3_workflow_rankings_comparison_questions_and_persistence():
    init_db()
    jd = (
        b"Required Qualifications:\n"
        b"- Python and FastAPI\n"
        b"- PostgreSQL databases\n"
        b"- Docker containers\n"
    )
    r_alice = (
        b"Skills:\n"
        b"- Python, FastAPI, PostgreSQL, Docker\n"
        b"Projects:\n"
        b"- Built FastAPI REST microservices backed by PostgreSQL databases and Docker containers\n"
    )
    r_bob = (
        b"Skills:\n"
        b"- Python\n"
        b"Projects:\n"
        b"- Built Python CLI scripts\n"
    )

    state = await run_phase3_workflow(
        jd_document={"filename": "jd_p3.txt", "content": jd},
        resume_documents=[
            {"filename": "bob_p3.txt", "content": r_bob},
            {"filename": "alice_p3.txt", "content": r_alice},
        ],
    )

    assert state["execution_status"] == "completed"
    rankings = state["rankings"]
    assert len(rankings) == 2
    assert rankings[0]["candidate_name"] == "alice_p3.txt"
    assert rankings[0]["rank"] == 1
    assert rankings[0]["score"] > rankings[1]["score"]

    rec = state["recommendations"]
    assert rec["human_decision_required"] is True
    assert "human" in rec["recommendation_summary"].lower()
    assert len(rec["comparison"]["score_differences"]) == 1

    # Interview questions tailored to Bob's missing skills (PostgreSQL / Docker)
    bob_id = rankings[1]["candidate_id"]
    bob_qs = rec["interview_questions"][bob_id]["questions"]
    assert len(bob_qs) >= 1
    assert any("PostgreSQL" in q or "Docker" in q for q in bob_qs)

    # Persisted in PostgreSQL
    persisted = load_recommendation(state["job_id"])
    assert persisted is not None
    assert persisted.ranked_candidates[0].candidate_name == "alice_p3.txt"


@pytest.mark.asyncio
async def test_phase3_endpoints_and_chatbot_tool_calling_trace(monkeypatch):
    init_db()
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")

    transport = httpx.ASGITransport(app=fastapi_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        jd = ("jd.txt", b"Required:\n- Python and FastAPI\n- PostgreSQL databases\n", "text/plain")
        r1 = ("alice.txt", b"Skills:\n- Python, FastAPI, PostgreSQL\nProjects:\n- Built FastAPI with PostgreSQL databases", "text/plain")
        r2 = ("bob.txt", b"Skills:\n- Python\nExperience:\n- Wrote Python automation scripts", "text/plain")

        rec_resp = await client.post("/agents/recommend", files=[("resume", r1), ("resume", r2), ("job_description", jd)])
        assert rec_resp.status_code == 200
        rec_body = rec_resp.json()
        job_id = rec_body["job_id"]
        assert rec_body["execution_status"] == "completed"
        assert len(rec_body["rankings"]) == 2

        # GET persisted recommendations
        get_rec = await client.get(f"/agents/recommendations/{job_id}")
        assert get_rec.status_code == 200
        assert get_rec.json()["job_id"] == job_id

        # Mock OpenRouter HTTP calls: first returns a tool call to rank_candidates, second returns final reply
        call_count = {"n": 0}

        class _FakeResp:
            def __init__(self, status_code, payload):
                self.status_code = status_code
                self._payload = payload
                self.text = json.dumps(payload)

            def raise_for_status(self):
                pass

            def json(self):
                return self._payload

        orig_post = httpx.AsyncClient.post

        async def fake_openrouter_post(self, url, *args, **kwargs):
            if "openrouter.ai" not in str(url):
                return await orig_post(self, url, *args, **kwargs)
            call_count["n"] += 1
            if call_count["n"] == 1:
                return _FakeResp(
                    200,
                    {
                        "model": "mock-tool-model",
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "tc_1",
                                            "type": "function",
                                            "function": {"name": "rank_candidates", "arguments": "{}"},
                                        }
                                    ],
                                }
                            }
                        ],
                    },
                )
            return _FakeResp(
                200,
                {
                    "model": "mock-tool-model",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "alice.txt ranks #1 based on verified deterministic scores.",
                            }
                        }
                    ],
                },
            )

        monkeypatch.setattr("app.services.chat.httpx.AsyncClient.post", fake_openrouter_post)

        chat_resp = await client.post(
            "/chat",
            json={
                "messages": [{"role": "user", "content": "Who is ranked #1?"}],
                "job_id": job_id,
            },
        )
        assert chat_resp.status_code == 200
        chat_body = chat_resp.json()
        assert "alice.txt" in chat_body["reply"]
        assert len(chat_body["tool_calls"]) == 1
        assert chat_body["tool_calls"][0]["tool"] == "rank_candidates"
        assert "alice.txt" in chat_body["tool_calls"][0]["output_preview"]
