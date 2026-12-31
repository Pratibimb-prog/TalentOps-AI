import re
from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional, Tuple
import httpx

from .services.analysis import get_analysis, fetch_analysis, invalidate_cache, cached_results
from .services.scoring import calculate_score
from .services.roadmap import generate_roadmap
from .services.chat import chat_with_openrouter, chat_with_openrouter_tools
from .services.db import check_connection, save_evaluation
from .services.evidence_service import extract_numbered_lines
from .agents.orchestrator import run_phase1_workflow, run_phase2_workflow, run_phase3_workflow
from .tools.evaluation_tools import get_skill_gaps
from .tools.recommendation_tools import (
    compare_candidates,
    get_all_evaluations,
    load_recommendation,
    rank_candidates,
)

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
    job_id: Optional[str] = None

class ChatResponse(BaseModel):
    reply: str
    model: str
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list)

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

def _format_numbered_block(records: List[Dict[str, object]], include_section: bool, max_chars: int = 4000) -> str:
    """Format line-numbered records for grounded LLM prompts."""
    lines: List[str] = []
    total = 0
    for rec in records:
        if include_section:
            formatted = f"[{rec['section']} | L{rec['line']}] {rec['text']}"
        else:
            formatted = f"[L{rec['line']}] {rec['text']}"
        if total + len(formatted) + 1 > max_chars:
            break
        lines.append(formatted)
        total += len(formatted) + 1
    return "\n".join(lines)


def _build_chat_context(
    analysis_ids: Optional[List[str]],
) -> Tuple[Optional[str], Dict[str, Dict[int, Dict[str, object]]]]:
    """Build a line-numbered, evidence-enforcing system prompt and line lookup index."""
    if not analysis_ids:
        return None, {}
    parts: List[str] = []
    line_index: Dict[str, Dict[int, Dict[str, object]]] = {}
    jd_included = False

    for aid in analysis_ids:
        data = fetch_analysis(aid)
        if not data:
            continue
        if not jd_included and data.get("job_description_text"):
            jd_records = extract_numbered_lines(data["job_description_text"])
            jd_block = _format_numbered_block(jd_records, include_section=False)
            if jd_block:
                parts.append(f"Job Description:\n{jd_block}")
                jd_included = True

        candidate = data.get("candidate") or aid
        edu = data.get("education") or []
        loc = data.get("location") or "N/A"
        resume_records = extract_numbered_lines(data.get("resume_text") or "")
        line_index[candidate] = {int(rec["line"]): rec for rec in resume_records}
        resume_block = _format_numbered_block(resume_records, include_section=True)
        parts.append(
            f"Candidate: {candidate}\nLocation: {loc}\nEducation: {edu}\n"
            f"Resume (numbered lines with section):\n{resume_block}"
        )

    if not parts:
        return None, {}

    system_prompt = (
        "You are TalentOps-AI assistant. Answer questions clearly and concisely.\n"
        "STRICT EVIDENCE & CITATION RULES:\n"
        "1. Every statement or claim you make using a candidate's resume MUST be backed by verbatim evidence from that resume.\n"
        "2. For every claim, explicitly state WHERE it comes from (candidate filename and section) and WHICH line number(s) (L<number>) you are referring to, along with a short verbatim quote, e.g. `[alice.txt | projects | L8]: \"Built FastAPI microservices\"`.\n"
        "3. Do NOT invent, infer, or assume skills or experience that are not explicitly present in the numbered resume lines.\n"
        "4. If evidence for a skill or requirement is missing from a resume, state \"Evidence not found in the resume\" rather than claiming the candidate lacks the skill.\n\n"
        + "\n\n---\n\n".join(parts)
    )
    return system_prompt, line_index


_LINE_REF_RE = re.compile(r"(?i)\b(?:line\s+|L)(\d+)\b")


def _extract_and_verify_citations(
    reply: str,
    line_index: Dict[str, Dict[int, Dict[str, object]]],
) -> List[Dict[str, Any]]:
    """Extract line references (e.g. L3, Line 3) from an LLM reply and verify against resume lines."""
    if not reply or not line_index:
        return []

    citations: List[Dict[str, Any]] = []
    seen: set[Tuple[str, int]] = set()
    candidate_names = list(line_index.keys())

    for match in _LINE_REF_RE.finditer(reply):
        line_num = int(match.group(1))
        # Look in a window before the match to see which candidate was named
        window_start = max(0, match.start() - 120)
        window = reply[window_start:match.end() + 40].lower()

        matched_candidates = [name for name in candidate_names if name.lower() in window]
        if not matched_candidates and len(candidate_names) == 1:
            matched_candidates = candidate_names

        if matched_candidates:
            for cand in matched_candidates:
                if (cand, line_num) in seen:
                    continue
                seen.add((cand, line_num))
                rec = line_index.get(cand, {}).get(line_num)
                if rec:
                    citations.append({
                        "candidate": cand,
                        "section": rec["section"],
                        "line": line_num,
                        "text": rec["text"],
                        "verified": True,
                    })
                else:
                    citations.append({
                        "candidate": cand,
                        "section": None,
                        "line": line_num,
                        "text": None,
                        "verified": False,
                    })
        else:
            # No specific candidate matched near the reference; check all candidates
            found_any = False
            for cand in candidate_names:
                rec = line_index.get(cand, {}).get(line_num)
                if rec and (cand, line_num) not in seen:
                    seen.add((cand, line_num))
                    citations.append({
                        "candidate": cand,
                        "section": rec["section"],
                        "line": line_num,
                        "text": rec["text"],
                        "verified": True,
                    })
                    found_any = True
            if not found_any and ("unknown", line_num) not in seen:
                seen.add(("unknown", line_num))
                citations.append({
                    "candidate": None,
                    "section": None,
                    "line": line_num,
                    "text": None,
                    "verified": False,
                })

    return citations


_CHAT_TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_all_evaluations",
            "description": "Retrieve all candidate evaluations, deterministic scores, and verification statuses for the current job.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rank_candidates",
            "description": "Rank verified candidates by deterministic evaluation score and list any candidates flagged for review.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_candidates",
            "description": "Compare verified candidates side-by-side on scores and matched requirements.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_skill_gaps",
            "description": "Get matched, partially matched, and missing-evidence requirements for a candidate by name or ID.",
            "parameters": {
                "type": "object",
                "properties": {"candidate": {"type": "string", "description": "Candidate filename or ID"}},
                "required": ["candidate"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_interview_questions",
            "description": "Retrieve tailored interview questions for a candidate based on their skill gaps and strengths.",
            "parameters": {
                "type": "object",
                "properties": {"candidate": {"type": "string", "description": "Candidate filename or ID"}},
                "required": ["candidate"],
            },
        },
    },
]


def _execute_chat_tool(tool_name: str, args: Dict[str, Any], job_id: str) -> Any:
    """Execute a recruitment tool requested by the OpenRouter LLM."""
    evals = get_all_evaluations(job_id)
    if tool_name == "get_all_evaluations":
        return [
            {
                "candidate_id": e.candidate_id,
                "candidate_name": e.candidate_name,
                "score": e.score,
                "verification_status": e.verification_status.value,
                "matched": e.matched_requirements,
                "partial": e.partially_matched_requirements,
                "missing": e.missing_requirements,
            }
            for e in evals
        ]
    if tool_name == "rank_candidates":
        ranked, flagged = rank_candidates(evals)
        return {
            "ranked_candidates": [r.model_dump(mode="json") for r in ranked],
            "flagged_candidates": flagged,
        }
    if tool_name == "compare_candidates":
        ranked, _ = rank_candidates(evals)
        by_id = {e.candidate_id: e for e in evals}
        return compare_candidates(ranked, by_id).model_dump(mode="json")
    if tool_name == "get_skill_gaps":
        target = (args.get("candidate") or "").lower()
        for e in evals:
            if target in e.candidate_name.lower() or target in e.candidate_id.lower():
                return {"candidate": e.candidate_name, **get_skill_gaps(e.details)}
        return {"error": f"Candidate '{args.get('candidate')}' not found."}
    if tool_name == "generate_interview_questions":
        rec = load_recommendation(job_id)
        target = (args.get("candidate") or "").lower()
        if rec:
            for qset in rec.interview_questions.values():
                if target in qset.candidate_name.lower() or target in qset.candidate_id.lower():
                    return qset.model_dump(mode="json")
        return {"error": f"Interview questions for '{args.get('candidate')}' not found."}
    return {"error": f"Unknown tool: {tool_name}"}


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        system_prompt, line_index = _build_chat_context(request.analysis_ids)
        if request.job_id:
            rec = load_recommendation(request.job_id)
            if rec:
                rec_summary = (
                    f"\n\nPersisted Recruitment Recommendation (job_id={request.job_id}):\n"
                    f"Summary: {rec.recommendation_summary}\n"
                    f"Ranked: {[r.model_dump(mode='json') for r in rec.ranked_candidates]}\n"
                    f"Flagged: {rec.flagged_candidates}\n"
                    "Use the provided tools when the recruiter asks for rankings, comparisons, skill gaps, or interview questions. "
                    "Never make autonomous hire/reject decisions."
                )
                system_prompt = (system_prompt or "") + rec_summary

        msgs = [{"role": m.role, "content": m.content} for m in request.messages]
        tool_calls_trace: List[Dict[str, Any]] = []

        if request.job_id:
            result = await chat_with_openrouter_tools(
                messages=msgs,
                tools=_CHAT_TOOL_DEFINITIONS,
                tool_executor=lambda name, args: _execute_chat_tool(name, args, request.job_id),
                model=request.model,
                system_prompt=system_prompt,
            )
            tool_calls_trace = result.get("tool_calls", [])
        else:
            result = await chat_with_openrouter(
                messages=msgs,
                model=request.model,
                system_prompt=system_prompt,
            )

        citations = _extract_and_verify_citations(result.get("reply", ""), line_index)
        return ChatResponse(
            reply=result["reply"],
            model=result["model"],
            citations=citations,
            tool_calls=tool_calls_trace,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=e.response.status_code, detail=f"OpenRouter API error: {e.response.text}")
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"OpenRouter request failed: {e}")


class AgentPhase1Response(BaseModel):
    job_id: str = ""
    job_profile: Dict[str, Any] = Field(default_factory=dict)
    candidate_ids: List[str] = Field(default_factory=list)
    candidate_profiles: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    errors: List[Dict[str, str]] = Field(default_factory=list)
    execution_status: str


@router.post("/agents/analyze", response_model=AgentPhase1Response)
async def agents_analyze_phase1(
    resume: List[UploadFile] = File(...),
    job_description: UploadFile = File(...),
    use_llm: bool = False,
):
    """Run Phase 1 LangGraph workflow (Job Analysis Agent -> Resume Analysis Agent)."""
    jd_bytes = await job_description.read()
    jd_input = {
        "filename": job_description.filename or "job_description.txt",
        "content": jd_bytes,
    }
    resume_inputs = []
    for rf in resume:
        resume_inputs.append({
            "filename": rf.filename or "resume.txt",
            "content": await rf.read(),
        })

    result = await run_phase1_workflow(
        jd_document=jd_input,
        resume_documents=resume_inputs,
        use_llm=use_llm,
    )
    if result.get("execution_status") == "failed_jd_extraction":
        raise HTTPException(
            status_code=400,
            detail=result.get("errors", [{"error": "JD extraction failed"}]),
        )
    return AgentPhase1Response(
        job_id=result.get("job_id", ""),
        job_profile=result.get("job_profile", {}),
        candidate_ids=result.get("candidate_ids", []),
        candidate_profiles=result.get("candidate_profiles", {}),
        errors=result.get("errors", []),
        execution_status=result.get("execution_status", "unknown"),
    )


class AgentPhase2Response(BaseModel):
    job_id: str = ""
    job_profile: Dict[str, Any] = Field(default_factory=dict)
    candidate_ids: List[str] = Field(default_factory=list)
    candidate_profiles: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    evaluations: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    verification_results: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    verified_candidate_ids: List[str] = Field(default_factory=list)
    errors: List[Dict[str, str]] = Field(default_factory=list)
    execution_status: str


@router.post("/agents/evaluate", response_model=AgentPhase2Response)
async def agents_evaluate_phase2(
    resume: List[UploadFile] = File(...),
    job_description: UploadFile = File(...),
    use_llm: bool = False,
):
    """Run Phase 2 LangGraph workflow (Job -> Resume -> Evaluation -> Verification)."""
    jd_bytes = await job_description.read()
    jd_input = {
        "filename": job_description.filename or "job_description.txt",
        "content": jd_bytes,
    }
    resume_inputs = [
        {"filename": rf.filename or "resume.txt", "content": await rf.read()}
        for rf in resume
    ]
    result = await run_phase2_workflow(
        jd_document=jd_input,
        resume_documents=resume_inputs,
        use_llm=use_llm,
    )
    if result.get("execution_status") == "failed_jd_extraction":
        raise HTTPException(
            status_code=400,
            detail=result.get("errors", [{"error": "JD extraction failed"}]),
        )
    return AgentPhase2Response(
        job_id=result.get("job_id", ""),
        job_profile=result.get("job_profile", {}),
        candidate_ids=result.get("candidate_ids", []),
        candidate_profiles=result.get("candidate_profiles", {}),
        evaluations=result.get("evaluations", {}),
        verification_results=result.get("verification_results", {}),
        verified_candidate_ids=result.get("verified_candidate_ids", []),
        errors=result.get("errors", []),
        execution_status=result.get("execution_status", "unknown"),
    )


class AgentPhase3Response(BaseModel):
    job_id: str = ""
    job_profile: Dict[str, Any] = Field(default_factory=dict)
    candidate_ids: List[str] = Field(default_factory=list)
    candidate_profiles: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    evaluations: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    verification_results: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    verified_candidate_ids: List[str] = Field(default_factory=list)
    rankings: List[Dict[str, Any]] = Field(default_factory=list)
    recommendations: Dict[str, Any] = Field(default_factory=dict)
    errors: List[Dict[str, str]] = Field(default_factory=list)
    execution_status: str


@router.post("/agents/recommend", response_model=AgentPhase3Response)
async def agents_recommend_phase3(
    resume: List[UploadFile] = File(...),
    job_description: UploadFile = File(...),
    use_llm: bool = False,
):
    """Run full Phase 3 LangGraph workflow (Job -> Resume -> Evaluation -> Verification -> Recommendation)."""
    jd_bytes = await job_description.read()
    jd_input = {
        "filename": job_description.filename or "job_description.txt",
        "content": jd_bytes,
    }
    resume_inputs = [
        {"filename": rf.filename or "resume.txt", "content": await rf.read()}
        for rf in resume
    ]
    result = await run_phase3_workflow(
        jd_document=jd_input,
        resume_documents=resume_inputs,
        use_llm=use_llm,
    )
    if result.get("execution_status") == "failed_jd_extraction":
        raise HTTPException(
            status_code=400,
            detail=result.get("errors", [{"error": "JD extraction failed"}]),
        )
    return AgentPhase3Response(
        job_id=result.get("job_id", ""),
        job_profile=result.get("job_profile", {}),
        candidate_ids=result.get("candidate_ids", []),
        candidate_profiles=result.get("candidate_profiles", {}),
        evaluations=result.get("evaluations", {}),
        verification_results=result.get("verification_results", {}),
        verified_candidate_ids=result.get("verified_candidate_ids", []),
        rankings=result.get("rankings", []),
        recommendations=result.get("recommendations", {}),
        errors=result.get("errors", []),
        execution_status=result.get("execution_status", "unknown"),
    )


@router.get("/agents/recommendations/{job_id}")
async def get_recommendations_endpoint(job_id: str):
    """Retrieve persisted RecruitmentRecommendation for a job_id."""
    rec = load_recommendation(job_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Recommendations not found")
    return rec.model_dump(mode="json")
