"""LangGraph Recruitment Orchestrator (Phase 1 & Phase 2)."""
from __future__ import annotations

from typing import Any, Dict, List

from langgraph.graph import END, START, StateGraph

from .evaluation_agent import run_candidate_evaluation_agent
from .job_analysis_agent import run_job_analysis_agent
from .recommendation_agent import run_recommendation_agent
from .resume_analysis_agent import run_resume_analysis_agent
from .state import RecruitmentState, UploadedDocumentInput
from .verification_agent import run_verification_agent


def _route_after_job_analysis(state: RecruitmentState) -> str:
    """Stop workflow immediately if JD extraction failed."""
    if state.get("execution_status") == "failed_jd_extraction" or not state.get("job_id"):
        return END
    return "resume_analysis"


def _route_after_resume_analysis(state: RecruitmentState) -> str:
    """Stop workflow if no valid resumes could be processed."""
    if not state.get("candidate_ids"):
        return END
    return "candidate_evaluation"


def _route_after_evaluation(state: RecruitmentState) -> str:
    """Stop workflow if no evaluations were produced."""
    if not state.get("evaluations"):
        return END
    return "verification"


def _route_after_verification(state: RecruitmentState) -> str:
    """Proceed to recommendation if evaluations exist (recommendation separates verified vs flagged)."""
    if not state.get("evaluations"):
        return END
    return "recommendation"


def build_phase1_graph():
    """Compile the Phase 1 LangGraph workflow (Job Analysis -> Resume Analysis)."""
    graph = StateGraph(RecruitmentState)
    graph.add_node("job_analysis", run_job_analysis_agent)
    graph.add_node("resume_analysis", run_resume_analysis_agent)

    graph.add_edge(START, "job_analysis")
    graph.add_conditional_edges(
        "job_analysis",
        _route_after_job_analysis,
        {"resume_analysis": "resume_analysis", END: END},
    )
    graph.add_edge("resume_analysis", END)
    return graph.compile()


def build_phase2_graph():
    """Compile the Phase 2 LangGraph workflow (Job -> Resume -> Evaluation -> Verification)."""
    graph = StateGraph(RecruitmentState)
    graph.add_node("job_analysis", run_job_analysis_agent)
    graph.add_node("resume_analysis", run_resume_analysis_agent)
    graph.add_node("candidate_evaluation", run_candidate_evaluation_agent)
    graph.add_node("verification", run_verification_agent)

    graph.add_edge(START, "job_analysis")
    graph.add_conditional_edges(
        "job_analysis",
        _route_after_job_analysis,
        {"resume_analysis": "resume_analysis", END: END},
    )
    graph.add_conditional_edges(
        "resume_analysis",
        _route_after_resume_analysis,
        {"candidate_evaluation": "candidate_evaluation", END: END},
    )
    graph.add_conditional_edges(
        "candidate_evaluation",
        _route_after_evaluation,
        {"verification": "verification", END: END},
    )
    graph.add_edge("verification", END)
    return graph.compile()


phase1_orchestrator = build_phase1_graph()
phase2_orchestrator = build_phase2_graph()


def build_phase3_graph():
    """Compile the full Recruitment Orchestrator (Job -> Resume -> Evaluation -> Verification -> Recommendation)."""
    graph = StateGraph(RecruitmentState)
    graph.add_node("job_analysis", run_job_analysis_agent)
    graph.add_node("resume_analysis", run_resume_analysis_agent)
    graph.add_node("candidate_evaluation", run_candidate_evaluation_agent)
    graph.add_node("verification", run_verification_agent)
    graph.add_node("recommendation", run_recommendation_agent)

    graph.add_edge(START, "job_analysis")
    graph.add_conditional_edges(
        "job_analysis",
        _route_after_job_analysis,
        {"resume_analysis": "resume_analysis", END: END},
    )
    graph.add_conditional_edges(
        "resume_analysis",
        _route_after_resume_analysis,
        {"candidate_evaluation": "candidate_evaluation", END: END},
    )
    graph.add_conditional_edges(
        "candidate_evaluation",
        _route_after_evaluation,
        {"verification": "verification", END: END},
    )
    graph.add_conditional_edges(
        "verification",
        _route_after_verification,
        {"recommendation": "recommendation", END: END},
    )
    graph.add_edge("recommendation", END)
    return graph.compile()


phase3_orchestrator = build_phase3_graph()


async def run_phase3_workflow(
    jd_document: UploadedDocumentInput,
    resume_documents: List[UploadedDocumentInput],
    use_llm: bool = False,
) -> Dict[str, Any]:
    """Execute the full Recruitment Orchestrator through Phase 3."""
    initial_state: RecruitmentState = {
        "jd_document": jd_document,
        "resume_documents": resume_documents,
        "use_llm": use_llm,
        "errors": [],
        "execution_status": "started",
    }
    return await phase3_orchestrator.ainvoke(initial_state)


async def run_phase1_workflow(
    jd_document: UploadedDocumentInput,
    resume_documents: List[UploadedDocumentInput],
    use_llm: bool = False,
) -> Dict[str, Any]:
    """Execute the Phase 1 Recruitment Orchestrator for a JD and candidate resumes."""
    initial_state: RecruitmentState = {
        "jd_document": jd_document,
        "resume_documents": resume_documents,
        "use_llm": use_llm,
        "errors": [],
        "execution_status": "started",
    }
    return await phase1_orchestrator.ainvoke(initial_state)


async def run_phase2_workflow(
    jd_document: UploadedDocumentInput,
    resume_documents: List[UploadedDocumentInput],
    use_llm: bool = False,
) -> Dict[str, Any]:
    """Execute the Phase 2 Recruitment Orchestrator (Job -> Resume -> Evaluation -> Verification)."""
    initial_state: RecruitmentState = {
        "jd_document": jd_document,
        "resume_documents": resume_documents,
        "use_llm": use_llm,
        "errors": [],
        "execution_status": "started",
    }
    return await phase2_orchestrator.ainvoke(initial_state)
