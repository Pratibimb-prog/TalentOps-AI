# TalentOps-AI

TalentOps-AI is a resume-analysis and candidate-ranking application with a FastAPI backend and a Streamlit interface. It accepts one or more candidate resumes and a job description, extracts text and candidate details, ranks candidates semantically against the role, and includes an OpenRouter-powered AI chat box to discuss candidates and job requirements.

## Features

- Upload multiple candidate resumes in PDF, DOCX, or TXT format
- Upload a job description in PDF, DOCX, or TXT format
- Extract resume keywords, education entries, and location information
- Compare each resume independently against the job description using semantic embeddings
- Single-click **Analyze & Score Candidates** workflow in Streamlit that ranks candidates from 0 to 10
- View matched keywords, missing keywords, and keyword overlap ratio for each candidate
- Chat with an LLM via the **OpenRouter API** directly in the Streamlit UI, with optional context from the uploaded resumes and job description
- Expose the full workflow (including hour-based roadmap generation) through a FastAPI REST API

## Technology

- FastAPI and Uvicorn
- Streamlit
- Pydantic
- PyPDF and python-docx
- sentence-transformers (`all-MiniLM-L6-v2`)
- NumPy
- httpx
- python-dotenv
- OpenRouter API
- pytest and pytest-asyncio

## Project Structure

```text
app/
  main.py                  # FastAPI application entry point
  api.py                   # REST API routes and request/response models
  streamlit_app.py         # Streamlit user interface (upload, ranking, OpenRouter chat)
  services/
    analysis.py            # Document parsing, keyword, education, and location extraction
    scoring.py             # Semantic similarity and candidate scoring
    chat.py                # OpenRouter LLM chat integration
    roadmap.py             # Hour-based roadmap generation (API-only)
tests/
  test_api.py              # API, scoring, and chat tests
.env                       # Local environment variables (OPENROUTER_API_KEY)
requirements.txt           # Python dependencies
pytest.ini                 # pytest configuration
run.txt                    # Quick start commands
```

## Requirements

- Python 3.9 or newer
- Internet access on the first scoring run to download the `all-MiniLM-L6-v2` model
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

Set your OpenRouter API key in `.env` at the project root:

```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

`.env` is listed in `.gitignore` so your key will not be committed.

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
2. Click **Analyze & Score Candidates** to view ranked candidate scores, score details, and extracted data.
3. Use **Chat with AI (OpenRouter)** at the bottom to ask questions (toggle **Include uploaded resumes & JD** to discuss the current candidates). The model defaults to `openrouter/free` and can be changed to any OpenRouter model slug.

The API documentation is available at:

- Swagger UI: `http://127.0.0.1:8000/docs`
- OpenAPI schema: `http://127.0.0.1:8000/openapi.json`

## API Usage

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

`model` (defaults to `openrouter/free`) and `analysis_ids` (optional candidate/JD context) are both optional.

### Generate a roadmap (API-only)

```http
POST /roadmap
Content-Type: application/json

{"analysis_id": "YOUR_ANALYSIS_ID", "time_available": 24}
```

`time_available` is expressed in hours. The roadmap endpoint remains available in the backend API (removed from the Streamlit UI).

## How Scoring Works

Each resume and the job description are encoded with `all-MiniLM-L6-v2`. Their cosine similarity is clamped to a 0-to-1 range and multiplied by 10. The result is supplemented by keyword counts, matched keywords, missing keywords, and keyword overlap ratio.

Analysis results are stored in an in-memory cache. Uploading a new set of documents clears the cache. Restarting the API also clears all analysis IDs.

## Testing

Run the test suite from the project root:

```powershell
.\venv\Scripts\pytest -v
```
