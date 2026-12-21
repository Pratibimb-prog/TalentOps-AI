# TalentOps-AI

TalentOps-AI is a resume-analysis and candidate-ranking application with a FastAPI backend, Neon Postgres persistence, and a Streamlit interface. It accepts one or more candidate resumes and a job description, extracts structured JD requirements and verifiable resume evidence, computes deterministic weighted scores, and includes an OpenRouter-powered AI chat box to discuss candidates and job requirements.

## Features

- Upload multiple candidate resumes and a job description in `PDF`, `DOCX`, or `TXT` format
- Extract resume keywords, education entries, location information, and section-tagged evidence units
- Extract structured, deduplicated requirements from the job description with importance levels (`must_have`, `important`, `preferred`)
- Match each JD requirement against verified resume excerpts using `all-MiniLM-L6-v2` embeddings and multi-signal evidence classification (`strong`, `partial`, `none`)
- Compute deterministic weighted evidence coverage scores from `0` to `10`
- Return explainable candidate evaluations with key strengths, areas requiring improvement, requirement-by-requirement breakdowns, and supporting resume excerpts
- Single-click **Analyze & Score Candidates** workflow in Streamlit
- Persist uploaded analyses and candidate evaluations in **Neon Postgres** (`analyses` and `evaluations` tables)
- Chat with an LLM via the **OpenRouter API** directly in the Streamlit UI, with line-numbered, section-tagged resume citations and programmatic citation verification (`Verified Evidence Citations`)
- Expose the full workflow (including hour-based roadmap generation and DB health checks) through a FastAPI REST API

## Technology

- FastAPI and Uvicorn
- Streamlit
- Pydantic
- Neon Postgres & `psycopg` (`psycopg[binary]`)
- PyPDF and `python-docx`
- `sentence-transformers` (`all-MiniLM-L6-v2`) and NumPy
- `httpx` and `python-dotenv`
- OpenRouter API
- `pytest` and `pytest-asyncio`

## Project Structure

```text
app/
  main.py                    # FastAPI entry point & lifespan DB initialization
  api.py                     # REST API routes and request/response models
  streamlit_app.py           # Streamlit UI (upload, ranking, OpenRouter chat)
  services/
    config.py                # Centralized weights, thresholds, and Pydantic schemas
    db.py                    # Neon Postgres persistence (pooled & direct connections)
    analysis.py              # Document parsing, keyword, education, and location extraction
    requirement_service.py   # Structured JD requirement extraction & caching
    evidence_service.py      # Verifiable resume evidence extraction & caching
    matching_service.py      # Semantic retrieval, verification, & evidence classification
    scoring.py               # Deterministic weighted scoring engine
    evaluation_service.py    # Explainable CandidateEvaluation builder
    chat.py                  # OpenRouter LLM chat integration
    roadmap.py               # Hour-based roadmap generation (API-only)
tests/
  test_api.py                # API, upload, chat, and ranking tests
  test_scoring_engine.py     # Unit, matching, and reliability tests
  test_db.py                 # Neon Postgres health and persistence tests
.env                         # Local environment variables (not committed)
requirements.txt             # Python dependencies
pytest.ini                   # pytest configuration
run.txt                      # Quick start commands
```

## Requirements

- Python 3.9 or newer
- Internet access on the first scoring run to download the `all-MiniLM-L6-v2` model
- A Neon Postgres database (`DATABASE_URL` and `DATABASE_URL_UNPOOLED` in `.env`; falls back to in-memory cache if unset)
- An OpenRouter API key in `.env` for the AI chat feature

## Installation

From the project root:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Configuration

Set your environment variables in `.env` at the project root (or run `neon env pull` to populate the Neon Postgres variables):

```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
DATABASE_URL=postgresql://...
DATABASE_URL_UNPOOLED=postgresql://...
```

- `DATABASE_URL` (pooled) is used for application runtime queries.
- `DATABASE_URL_UNPOOLED` (direct) is used for schema initialization (`CREATE TABLE IF NOT EXISTS ...`).
- `.env` is listed in `.gitignore` so secrets are never committed.

## Running the Application

Start the API first:

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Then start Streamlit in a second terminal:

```powershell
streamlit run app/streamlit_app.py
```

Open the Streamlit interface in the browser window that appears:
1. Upload one or more resumes and a job description (`PDF`, `DOCX`, or `TXT`).
2. Click **Analyze & Score Candidates** to view ranked candidate scores, explainable score details, and extracted data.
3. Use **Chat with AI (OpenRouter)** at the bottom to ask questions (toggle **Include uploaded resumes & JD** to discuss the current candidates). The model defaults to `openrouter/free` and can be changed to any OpenRouter model slug.

The API documentation is available at:

- Swagger UI: `http://127.0.0.1:8000/docs`
- OpenAPI schema: `http://127.0.0.1:8000/openapi.json`

## API Usage

### Check database health

```http
GET /health/db
```

Verifies live Neon Postgres connectivity and returns the database name and PostgreSQL version.

### Upload resumes and a job description

```http
POST /upload
Content-Type: multipart/form-data
```

Form fields:

- `resume`: one or more resume files
- `job_description`: one job description file

PowerShell example using one resume:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/upload" `
  -F "resume=@C:\path\resume.pdf" `
  -F "job_description=@C:\path\job-description.txt"
```

The response contains a separate `analysis_id` for every resume.

### Retrieve an analysis

```http
GET /analysis/{analysis_id}
```

### Score one candidate

```http
POST /score
Content-Type: application/json

{"analysis_id": "YOUR_ANALYSIS_ID"}
```

### Score all candidates

```http
POST /score-all
Content-Type: application/json

{"analysis_ids": ["ANALYSIS_ID_1", "ANALYSIS_ID_2"]}
```

### Chat with OpenRouter LLM

```http
POST /chat
Content-Type: application/json

{
  "messages": [{"role": "user", "content": "Who is the strongest Python candidate?"}],
  "model": "openrouter/free",
  "analysis_ids": ["ANALYSIS_ID_1", "ANALYSIS_ID_2"]
}
```

`model` (defaults to `openrouter/free`) and `analysis_ids` (optional candidate/JD context) are both optional. When `analysis_ids` are provided, resume lines are passed with section tags and 1-based line numbers (`[<section> | L<line>]`), the LLM is instructed (`temperature=0`) to cite the candidate file, section, line number, and verbatim quote for every claim, and the response includes a `citations` list with programmatic verification (`verified: true/false`).

### Generate a roadmap (API-only)

```http
POST /roadmap
Content-Type: application/json

{"analysis_id": "YOUR_ANALYSIS_ID", "time_available": 24}
```

`time_available` is expressed in hours. The roadmap endpoint remains available in the backend API (removed from the Streamlit UI).

## How Scoring Works

1. **Requirement Extraction** ([requirement_service.py](file:///c:/Users/HP/Desktop/TalentOps-AI/app/services/requirement_service.py)): Extracts deduplicated JD requirements categorized by importance (`must_have`: weight `3.0`, `important`: weight `2.0`, `preferred`: weight `1.0`).
2. **Evidence Extraction** ([evidence_service.py](file:///c:/Users/HP/Desktop/TalentOps-AI/app/services/evidence_service.py)): Splits each resume into verbatim, section-tagged evidence units.
3. **Matching & Verification** ([matching_service.py](file:///c:/Users/HP/Desktop/TalentOps-AI/app/services/matching_service.py)): Uses `all-MiniLM-L6-v2` embeddings to retrieve top matching evidence units, programmatically verifies that supporting excerpts exist verbatim in the resume, and classifies each requirement as `strong` (`1.0`), `partial` (`0.5`), or `none` (`0.0`).
4. **Deterministic Scoring** ([scoring.py](file:///c:/Users/HP/Desktop/TalentOps-AI/app/services/scoring.py)): Computes weighted evidence coverage on a `0–10` scale:
   `Final Score = 10 × Sum(weight × evidence_score) / Sum(all requirement weights)`
5. **Explainable Evaluation** ([evaluation_service.py](file:///c:/Users/HP/Desktop/TalentOps-AI/app/services/evaluation_service.py)): Returns matched/partial/missing requirements, supporting excerpts, key strengths, areas requiring improvement, and supplementary keyword overlap stats.

Analyses and evaluations are cached in memory and persisted in Neon Postgres (`analyses` and `evaluations` tables) so they survive server restarts.

## Testing

Run the full test suite from the project root:

```powershell
.\venv\Scripts\pytest tests -v
```
