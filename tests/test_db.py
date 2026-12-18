"""Integration tests for Neon Postgres persistence and connection health."""
from __future__ import annotations

import pytest
import httpx

from app.main import app as fastapi_app
from app.services.analysis import cached_results
from app.services.db import get_evaluation, init_db, is_db_configured


@pytest.mark.skipif(not is_db_configured(), reason="DATABASE_URL not configured")
@pytest.mark.asyncio
async def test_db_health_endpoint():
    init_db()
    transport = httpx.ASGITransport(app=fastapi_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.get("/health/db")
        assert resp.status_code == 200
        body = resp.json()
        assert body["connected"] is True
        assert body["database"] == "neondb"


@pytest.mark.skipif(not is_db_configured(), reason="DATABASE_URL not configured")
@pytest.mark.asyncio
async def test_analysis_and_evaluation_persist_across_cache_clear():
    init_db()
    transport = httpx.ASGITransport(app=fastapi_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resume = ("persist_test.txt", b"Skills:\n- Python, FastAPI, PostgreSQL", "text/plain")
        jd = ("jd_test.txt", b"Required:\n- Python and FastAPI\n- PostgreSQL", "text/plain")

        upload = await client.post("/upload", files=[("resume", resume), ("job_description", jd)])
        assert upload.status_code == 200
        aid = upload.json()["analyses"][0]["analysis_id"]

        # Simulate server restart by clearing in-memory cache
        cached_results.clear()

        # Should recover from Neon Postgres
        get_resp = await client.get(f"/analysis/{aid}")
        assert get_resp.status_code == 200
        assert get_resp.json()["analysis_id"] == aid

        # Score should compute and persist evaluation in Postgres
        score_resp = await client.post("/score", json={"analysis_id": aid})
        assert score_resp.status_code == 200
        persisted = get_evaluation(aid)
        assert persisted is not None
        persisted_score, persisted_details = persisted
        assert persisted_score == score_resp.json()["score"]
        assert "requirement_breakdown" in persisted_details
