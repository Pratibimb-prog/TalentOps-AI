from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional
import httpx

from .services.analysis import get_analysis, fetch_analysis, invalidate_cache, cached_results
from .services.scoring import calculate_score
from .services.roadmap import generate_roadmap
from .services.chat import chat_with_openrouter
from .services.db import check_connection, save_evaluation

router = APIRouter()

class CandidateAnalysis(BaseModel):
    analysis_id: str = Field(..., description="Identifier for this candidate's analysis")
    candidate: str = Field("", description="Original resume filename")
    data: Dict[str, Any]

class AnalysisResponse(BaseModel):
    """Returned by /upload — one entry per uploaded resume."""
    analyses: List[CandidateAnalysis]

class SingleAnalysisResponse(BaseModel):
    analysis_id: str = Field(..., description="Identifier for the analysis result")
    data: Dict[str, Any]

class ScoreRequest(BaseModel):
    analysis_id: str

class ScoreResponse(BaseModel):
    score: float
    details: Dict[str, Any]

class ScoreAllRequest(BaseModel):
    analysis_ids: List[str]

class CandidateScore(BaseModel):
    analysis_id: str
    candidate: str = ""
    score: float
    details: Dict[str, Any]

class ScoreAllResponse(BaseModel):
    scores: List[CandidateScore]

class RoadmapRequest(BaseModel):
    analysis_id: str
    time_available: int = Field(..., description="Time available in hours")

class RoadmapResponse(BaseModel):
    roadmap: Dict[str, Any]

class ChatMessage(BaseModel):
    role: str = Field(..., description="Message role: user, assistant, or system")
    content: str = Field(..., description="Message content")

class ChatRequest(BaseModel):
    messages: List[ChatMessage] = Field(..., min_length=1)
    model: Optional[str] = None
    analysis_ids: Optional[List[str]] = None

class ChatResponse(BaseModel):
    reply: str
    model: str

@router.post("/upload", response_model=AnalysisResponse)
async def upload_documents(resume: List[UploadFile] = File(...), job_description: UploadFile = File(...)):
    try:
        results = await get_analysis(resume, job_description)
        analyses = [
            CandidateAnalysis(
                analysis_id=aid,
                candidate=data.get("candidate", ""),
                data=data,
            )
            for aid, data in results
        ]
        return AnalysisResponse(analyses=analyses)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/health/db")
async def db_health():
    """Verify live Neon Postgres connectivity."""
    try:
        return check_connection()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Database connection failed: {e}")

@router.get("/analysis/{analysis_id}", response_model=SingleAnalysisResponse)
async def get_analysis_endpoint(analysis_id: str):
    data = fetch_analysis(analysis_id)
    if not data:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return SingleAnalysisResponse(analysis_id=analysis_id, data=data)

@router.post("/score", response_model=ScoreResponse)
async def score_analysis(request: ScoreRequest):
    data = fetch_analysis(request.analysis_id)
    if not data:
        raise HTTPException(status_code=404, detail="Analysis not found")
    try:
        score, details = calculate_score(data)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    save_evaluation(request.analysis_id, score, details)
    return ScoreResponse(score=score, details=details)

@router.post("/score-all", response_model=ScoreAllResponse)
async def score_all(request: ScoreAllRequest):
    """Score every candidate in a single call."""
    scores = []
    for aid in request.analysis_ids:
        data = fetch_analysis(aid)
        if not data:
            raise HTTPException(status_code=404, detail=f"Analysis {aid} not found")
        try:
            score, details = calculate_score(data)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        save_evaluation(aid, score, details)
        scores.append(CandidateScore(
            analysis_id=aid,
            candidate=data.get("candidate", ""),
            score=score,
            details=details,
        ))
    return ScoreAllResponse(scores=scores)

@router.post("/roadmap", response_model=RoadmapResponse)
async def roadmap(request: RoadmapRequest):
    data = fetch_analysis(request.analysis_id)
    if not data:
        raise HTTPException(status_code=404, detail="Analysis not found")
    roadmap = generate_roadmap(data, request.time_available)
    return RoadmapResponse(roadmap=roadmap)

def _build_chat_context(analysis_ids: Optional[List[str]]) -> Optional[str]:
    """Build a concise system prompt from cached candidate analyses if requested."""
    if not analysis_ids:
        return None
    parts: List[str] = []
    jd_included = False
    for aid in analysis_ids:
        data = fetch_analysis(aid)
        if not data:
            continue
        if not jd_included and data.get("job_description_text"):
            parts.append(f"Job Description:\n{data['job_description_text'][:2000]}")
            jd_included = True
        candidate = data.get("candidate") or aid
        edu = data.get("education") or []
        loc = data.get("location") or "N/A"
        resume_snippet = (data.get("resume_text") or "")[:2000]
        parts.append(
            f"Candidate: {candidate}\nLocation: {loc}\nEducation: {edu}\nResume:\n{resume_snippet}"
        )
    if not parts:
        return None
    return (
        "You are TalentOps-AI assistant. Answer questions clearly and concisely. "
        "Use the following uploaded job description and candidate resume context when relevant:\n\n"
        + "\n\n---\n\n".join(parts)
    )

@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        system_prompt = _build_chat_context(request.analysis_ids)
        msgs = [{"role": m.role, "content": m.content} for m in request.messages]
        result = await chat_with_openrouter(
            messages=msgs,
            model=request.model,
            system_prompt=system_prompt,
        )
        return ChatResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=e.response.status_code, detail=f"OpenRouter API error: {e.response.text}")
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"OpenRouter request failed: {e}")
