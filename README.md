# TalentOps-AI

TalentOps-AI is a resume-analysis application with a FastAPI backend and a Streamlit interface. It accepts one or more resumes and a job description, extracts text and candidate details, ranks candidates against the role, and generates a time-based learning or preparation roadmap.

## Features

- Upload multiple resumes in PDF, DOCX, or TXT format
- Upload a job description in PDF, DOCX, or TXT format
- Extract resume keywords, education entries, and location information
- Compare each resume with the job description using semantic embeddings
- Rank candidates with a score from 0 to 10
- View matched and missing keywords for each candidate
- Generate an hour-by-hour roadmap based on available time
- Optionally summarize roadmaps through a local Ollama `llama3` model
- Expose the same workflow through a FastAPI REST API

## Technology

- FastAPI and Uvicorn
- Streamlit
- Pydantic
- PyPDF and python-docx
- sentence-transformers (`all-MiniLM-L6-v2`)
- NumPy
- httpx
- pytest

## Project Structure

```text
app/
  main.py                  # FastAPI application entry point
  api.py                   # REST API routes and request/response models
  streamlit_app.py         # Streamlit user interface
  services/
    analysis.py            # Document parsing and keyword extraction
    scoring.py             # Semantic similarity and candidate scoring
    roadmap.py             # Hour-based roadmap generation
tests/
  test_api.py              # API and scoring tests
requirements.txt           # Python dependencies
pytest.ini                 # pytest configuration
run.txt                    # Quick start commands
```

## Requirements

- Python 3.9 or newer
- Internet access on the first scoring run to download the `all-MiniLM-L6-v2` model
- Ollama only if roadmap summaries are needed in Streamlit

## Installation

From the project root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Running the Application

Start the API first:

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Then start Streamlit in a second terminal:

```powershell
streamlit run app/streamlit_app.py
```

Open the Streamlit interface in the browser window that appears. The API documentation is available at:

- Swagger UI: `http://127.0.0.1:8000/docs`
- Reusable OpenAPI schema: `http://127.0.0.1:8000/openapi.json`

## Optional Ollama Summary

The Streamlit roadmap view attempts to send the generated roadmap to a local Ollama instance using the `llama3` model:

```text
http://localhost:11434/api/generate
```

With Ollama installed, make the model available with:

```powershell
ollama pull llama3
ollama serve
```

The roadmap remains available through the API even if Ollama is not running.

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

### Generate a roadmap

```http
POST /roadmap
Content-Type: application/json

{"analysis_id": "YOUR_ANALYSIS_ID", "time_available": 24}
```

`time_available` is expressed in hours. The Streamlit interface converts days to hours before calling this endpoint.

## How Scoring Works

Each resume and the job description are encoded with `all-MiniLM-L6-v2`. Their cosine similarity is clamped to a 0-to-1 range and multiplied by 10. The result is supplemented by keyword counts, matched keywords, missing keywords, and keyword overlap ratio.

Analysis results are stored in an in-memory cache. Uploading a new set of documents clears the cache. Restarting the API also clears all analysis IDs.

## Testing

Run the test suite from the project root:

```powershell
pytest -q
```
