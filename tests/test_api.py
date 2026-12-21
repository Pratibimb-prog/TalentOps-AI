import io
import json

import pytest
import httpx
from docx import Document
from pypdf import PdfWriter

from app.main import app as fastapi_app
from app.services.analysis import cached_results

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_file(content: str, filename: str = "file.txt"):
    return (filename, content.encode(), "text/plain")

def _make_docx_file(text: str, filename: str = "doc.docx"):
    doc = Document()
    doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return (filename, buf.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")

def _upload_files(resume_tuples, jd_tuple):
    """Build multipart file list. resume_tuples can be a single tuple or a list."""
    if not isinstance(resume_tuples, list):
        resume_tuples = [resume_tuples]
    files = [("resume", r) for r in resume_tuples]
    files.append(("job_description", jd_tuple))
    return files

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _clear_cache():
    cached_results.clear()
    yield
    cached_results.clear()

@pytest.fixture
async def client():
    transport = httpx.ASGITransport(app=fastapi_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
        yield ac

# ---------------------------------------------------------------------------
# Tests — upload and analysis
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_single_resume_upload(client: httpx.AsyncClient):
    resume = _make_file("John Doe experience in python data science")
    jd = _make_file("Looking for python data science expertise")
    resp = await client.post("/upload", files=_upload_files(resume, jd))
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["analyses"]) == 1
    assert body["analyses"][0]["analysis_id"]

@pytest.mark.asyncio
async def test_same_documents_produce_same_analysis_id(client: httpx.AsyncClient):
    resume = _make_file("John Doe experience in python data science")
    jd = _make_file("Looking for python data science expertise")
    files = _upload_files(resume, jd)
    resp1 = await client.post("/upload", files=files)
    resp2 = await client.post("/upload", files=files)
    id1 = resp1.json()["analyses"][0]["analysis_id"]
    id2 = resp2.json()["analyses"][0]["analysis_id"]
    assert id1 == id2

@pytest.mark.asyncio
async def test_changing_document_invalidates_cache(client: httpx.AsyncClient):
    r1 = _make_file("A B C")
    jd = _make_file("X Y Z")
    id1 = (await client.post("/upload", files=_upload_files(r1, jd))).json()["analyses"][0]["analysis_id"]
    r2 = _make_file("A B D")
    id2 = (await client.post("/upload", files=_upload_files(r2, jd))).json()["analyses"][0]["analysis_id"]
    assert id1 != id2
    assert (await client.get(f"/analysis/{id1}")).status_code == 404

@pytest.mark.asyncio
async def test_invalid_json_returns_clear_error(client: httpx.AsyncClient):
    resp = await client.post("/score", json={})
    assert resp.status_code == 422
    resp2 = await client.post("/score", data="not a json")
    assert resp2.status_code == 422

@pytest.mark.asyncio
async def test_docx_upload(client: httpx.AsyncClient):
    resume = _make_docx_file("experienced python fast developer", filename="resume.docx")
    jd = _make_file("seeking python developer", filename="jd.txt")
    resp = await client.post("/upload", files=_upload_files(resume, jd))
    assert resp.status_code == 200
    data = resp.json()["analyses"][0]["data"]
    assert "python" in data["resume_keywords"]
    assert "developer" in data["resume_keywords"]

@pytest.mark.asyncio
async def test_roadmap_time_type(client: httpx.AsyncClient):
    resume = _make_file("python java")
    jd = _make_file("python")
    upload = await client.post("/upload", files=_upload_files(resume, jd))
    aid = upload.json()["analyses"][0]["analysis_id"]
    roadmap_resp = await client.post("/roadmap", json={"analysis_id": aid, "time_available": 3})
    assert roadmap_resp.status_code == 200
    data = roadmap_resp.json()
    assert len(data["roadmap"]) == 3
    for key in data["roadmap"]:
        assert key.startswith("hour_")

# ---------------------------------------------------------------------------
# Tests — semantic scoring
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_score_returns_valid_structure(client: httpx.AsyncClient):
    """Score response has the expected fields including keyword details."""
    resume = _make_file("experienced python data scientist with machine learning")
    jd = _make_file("looking for python data scientist with deep learning")
    upload = await client.post("/upload", files=_upload_files(resume, jd))
    aid = upload.json()["analyses"][0]["analysis_id"]
    score_resp = await client.post("/score", json={"analysis_id": aid})
    assert score_resp.status_code == 200
    payload = score_resp.json()
    # Score should be between 0 and 10
    assert 0 <= payload["score"] <= 10
    details = payload["details"]
    assert "matched_keywords" in details
    assert "missing_keywords" in details
    assert "keyword_overlap_ratio" in details
    assert "resume_keyword_count" in details
    assert "job_description_keyword_count" in details

@pytest.mark.asyncio
async def test_similar_resume_scores_higher_than_unrelated(client: httpx.AsyncClient):
    """A resume closely matching the JD should score higher than an unrelated one."""
    good_resume = _make_file(
        "Senior Python developer with 5 years experience in Django REST APIs and PostgreSQL databases",
        filename="good.txt",
    )
    bad_resume = _make_file(
        "Professional pastry chef experienced in French cuisine and bakery management",
        filename="bad.txt",
    )
    jd = _make_file(
        "We are hiring a Python backend developer skilled in Django and PostgreSQL",
        filename="jd.txt",
    )
    upload = await client.post("/upload", files=_upload_files([good_resume, bad_resume], jd))
    analyses = upload.json()["analyses"]
    ids = [a["analysis_id"] for a in analyses]
    score_resp = await client.post("/score-all", json={"analysis_ids": ids})
    scores = score_resp.json()["scores"]
    assert scores[0]["score"] > scores[1]["score"], "Matching resume should score higher"

@pytest.mark.asyncio
async def test_identical_texts_score_max(client: httpx.AsyncClient):
    """Identical resume and JD text should produce a perfect or near-perfect score."""
    text = "Python developer with experience in machine learning and data pipelines"
    resume = _make_file(text)
    jd = _make_file(text)
    upload = await client.post("/upload", files=_upload_files(resume, jd))
    aid = upload.json()["analyses"][0]["analysis_id"]
    score_resp = await client.post("/score", json={"analysis_id": aid})
    assert score_resp.json()["score"] >= 9.5  # should be ~10.0

# ---------------------------------------------------------------------------
# Tests — multiple resumes (per-candidate)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_multiple_resumes_return_separate_analyses(client: httpx.AsyncClient):
    r1 = _make_file("python django flask", filename="alice.txt")
    r2 = _make_file("javascript react nextjs", filename="bob.txt")
    jd = _make_file("looking for python react developer", filename="jd.txt")
    resp = await client.post("/upload", files=_upload_files([r1, r2], jd))
    assert resp.status_code == 200
    analyses = resp.json()["analyses"]
    assert len(analyses) == 2
    assert analyses[0]["analysis_id"] != analyses[1]["analysis_id"]
    assert analyses[0]["candidate"] == "alice.txt"
    assert analyses[1]["candidate"] == "bob.txt"
    # Keywords are NOT merged
    assert "python" in analyses[0]["data"]["resume_keywords"]
    assert "python" not in analyses[1]["data"]["resume_keywords"]
    assert "react" in analyses[1]["data"]["resume_keywords"]

@pytest.mark.asyncio
async def test_score_all_ranks_correctly(client: httpx.AsyncClient):
    """Score-all should rank a perfect-match resume above a partial match."""
    r1 = _make_file("python developer")                     # partial match
    r2 = _make_file("python react angular web developer")   # closer match
    jd = _make_file("python react angular web developer")
    upload = await client.post("/upload", files=_upload_files([r1, r2], jd))
    analyses = upload.json()["analyses"]
    ids = [a["analysis_id"] for a in analyses]
    score_resp = await client.post("/score-all", json={"analysis_ids": ids})
    scores = score_resp.json()["scores"]
    assert len(scores) == 2
    assert scores[1]["score"] > scores[0]["score"]

# ---------------------------------------------------------------------------
# Tests — OpenRouter chat
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_chat_missing_api_key_returns_400(client: httpx.AsyncClient, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "your_openrouter_api_key_here")
    resp = await client.post("/chat", json={"messages": [{"role": "user", "content": "Hello"}]})
    assert resp.status_code == 400
    assert "OPENROUTER_API_KEY" in resp.json()["detail"]

@pytest.mark.asyncio
async def test_chat_with_mocked_openrouter(client: httpx.AsyncClient, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    captured = {}

    async def fake_chat(messages, model=None, system_prompt=None):
        captured["messages"] = messages
        captured["model"] = model
        captured["system_prompt"] = system_prompt
        return {"reply": "Alice is a strong Python match.", "model": model or "default-model"}

    monkeypatch.setattr("app.api.chat_with_openrouter", fake_chat)

    # Upload a resume and JD so we can also test passing analysis_ids context
    r1 = _make_file("Alice Python Django developer", filename="alice.txt")
    jd = _make_file("Looking for Python Django developer", filename="jd.txt")
    upload = await client.post("/upload", files=_upload_files(r1, jd))
    aid = upload.json()["analyses"][0]["analysis_id"]

    resp = await client.post(
        "/chat",
        json={
            "messages": [{"role": "user", "content": "Who fits best?"}],
            "model": "openai/gpt-4o-mini",
            "analysis_ids": [aid],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["reply"] == "Alice is a strong Python match."
    assert body["model"] == "openai/gpt-4o-mini"
    assert captured["system_prompt"] is not None
    assert "alice.txt" in captured["system_prompt"]


@pytest.mark.asyncio
async def test_chat_grounding_numbered_lines_and_citation_verification(client: httpx.AsyncClient, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    captured = {}

    async def fake_chat(messages, model=None, system_prompt=None):
        captured["system_prompt"] = system_prompt
        return {
            "reply": (
                'Alice demonstrates FastAPI in [alice.txt | projects | L4]: "Built FastAPI microservices". '
                "Also checking nonexistent L99."
            ),
            "model": model or "default-model",
        }

    monkeypatch.setattr("app.api.chat_with_openrouter", fake_chat)

    resume_text = "Skills:\nPython, Docker\nProjects:\nBuilt FastAPI microservices"
    r1 = _make_file(resume_text, filename="alice.txt")
    jd = _make_file("Looking for FastAPI developer", filename="jd.txt")
    upload = await client.post("/upload", files=_upload_files(r1, jd))
    aid = upload.json()["analyses"][0]["analysis_id"]

    resp = await client.post(
        "/chat",
        json={
            "messages": [{"role": "user", "content": "Does Alice know FastAPI?"}],
            "analysis_ids": [aid],
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    # System prompt must include line-numbered section tags and strict citation rules
    assert "[skills | L2] Python, Docker" in captured["system_prompt"]
    assert "[projects | L4] Built FastAPI microservices" in captured["system_prompt"]
    assert "STRICT EVIDENCE & CITATION RULES" in captured["system_prompt"]

    # Citations should verify L4 and flag L99 as unverified
    citations = {c["line"]: c for c in body["citations"]}
    assert citations[4]["verified"] is True
    assert citations[4]["candidate"] == "alice.txt"
    assert citations[4]["section"] == "projects"
    assert citations[4]["text"] == "Built FastAPI microservices"
    assert citations[99]["verified"] is False
