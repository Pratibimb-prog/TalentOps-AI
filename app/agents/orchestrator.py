"""LangGraph Recruitment Orchestrator (Phase 1: Job Analysis -> Resume Analysis)."""
from __future__ import annotations

from typing import Any, Dict, List

from langgraph.graph import END, START, StateGraph

from .job_analysis_agent import run_job_analysis_agent
from .resume_analysis_agent import run_resume_analysis_agent
from .state import RecruitmentState, UploadedDocumentInput


def _route_after_job_analysis(state: RecruitmentState) -> str:
    """Stop workflow immediately if JD extraction failed."""
    if state.get("execution_status") == "failed_jd_extraction" or not state.get("job_id"):
        return END
    return "resume_analysis"


def build_phase1_graph():
    """Compile the Phase 1 LangGraph workflow."""
    graph = StateGraph(RecruitmentState)
    graph.add_node("job_analysis", run_job_analysis_agent)
    graph.add_node("resume_analysis", run_resume_analysis_agent)

    graph.add_edge(START, "job_analysis")
    graph.add_conditional_edges(
        "job_analysis",
        _route_after_job_analysis,
        {
            "resume_analysis": "resume_analysis",
            END: END,
        },
    )
    graph.add_edge("resume_analysis", END)
    return graph.compile()


phase1_orchestrator = build_phase1_graph()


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
