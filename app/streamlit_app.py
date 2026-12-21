import streamlit as st
import httpx

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="TalentOps-AI", layout="wide")

st.title("TalentOps-AI")

resume_files = st.file_uploader(
    "Upload Resume(s) (PDF, DOCX, TXT)", type=["pdf", "docx", "txt"], accept_multiple_files=True
)
job_file = st.file_uploader("Upload Job Description (PDF, DOCX, TXT)", type=["pdf", "docx", "txt"])

if st.button("Analyze & Score Candidates"):
    if not resume_files or not job_file:
        st.error("At least one resume and a job description must be uploaded.")
    else:
        job_type = job_file.type or "application/octet-stream"
        files = []
        for rf in resume_files:
            rt = rf.type or "application/octet-stream"
            files.append(("resume", (rf.name, rf.read(), rt)))
        files.append(("job_description", (job_file.name, job_file.read(), job_type)))
        try:
            with st.spinner("Analyzing and scoring candidates..."):
                upload_resp = httpx.post(f"{API_URL}/upload", files=files, timeout=60.0)
                upload_resp.raise_for_status()
                analyses = upload_resp.json()["analyses"]
                st.session_state.analyses = analyses

                ids = [a["analysis_id"] for a in analyses]
                score_resp = httpx.post(
                    f"{API_URL}/score-all", json={"analysis_ids": ids}, timeout=60.0
                )
                score_resp.raise_for_status()
                scores = score_resp.json()["scores"]
                scores.sort(key=lambda s: s["score"], reverse=True)
                st.session_state.scores = scores
        except httpx.HTTPError as e:
            st.error(f"Analysis & scoring failed: {e}")

if "analyses" in st.session_state and "scores" in st.session_state:
    analyses = st.session_state.analyses
    scores = st.session_state.scores

    st.success(f"Analysed and scored {len(analyses)} candidate(s)")

    st.subheader("🏆 Candidate Rankings")
    for rank, s in enumerate(scores, 1):
        label = s.get("candidate") or s["analysis_id"]
        details = s["details"]
        st.markdown(f"**{rank}. {label}** — Score: **{s['score']}** / 10")
        if details.get("explanation"):
            st.caption(details["explanation"])
        with st.expander("Score Details"):
            if details.get("key_strengths"):
                st.markdown("**Key Strengths**")
                for item in details["key_strengths"]:
                    st.markdown(f"- {item}")
            if details.get("areas_requiring_improvement"):
                st.markdown("**Areas Requiring Improvement**")
                for item in details["areas_requiring_improvement"]:
                    st.markdown(f"- {item}")
            if details.get("requirement_breakdown"):
                st.markdown("**Requirement Breakdown**")
                for req in details["requirement_breakdown"]:
                    st.markdown(
                        f"- **{req['requirement']}** (`{req['importance']}`, weight {req['weight']}) — "
                        f"Evidence: `{req['evidence_level']}` (score {req['evidence_score']}, sim {req['similarity_score']})"
                    )
                    for ev in req.get("supporting_evidence", []):
                        st.caption(f"  [{ev['section']}] \"{ev['text']}\"")
            st.json(details)

    st.subheader("📄 Extracted Candidate Data")
    for a in analyses:
        with st.expander(f"📄 {a['candidate'] or a['analysis_id']}"):
            st.json(a["data"])

# ---------------------------------------------------------------------------
# OpenRouter LLM Chat Box
# ---------------------------------------------------------------------------
st.divider()
st.subheader("💬 Chat with AI (OpenRouter)")

col1, col2, col3 = st.columns([3, 2, 1])
with col1:
    chat_model = st.text_input(
        "OpenRouter Model",
        value="openrouter/free",
        help="Use 'openrouter/free' to auto-select an available free model, or enter any OpenRouter slug (e.g. meta-llama/llama-3.1-8b-instruct, openai/gpt-4o-mini)",
    )
with col2:
    include_context = st.checkbox(
        "Include uploaded resumes & JD",
        value="analyses" in st.session_state,
        disabled="analyses" not in st.session_state,
    )
with col3:
    st.write("")
    if st.button("Clear Chat"):
        st.session_state.chat_messages = []
        st.rerun()

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

for msg in st.session_state.chat_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            with st.expander("Verified Evidence Citations"):
                for c in msg["citations"]:
                    status = "✓" if c.get("verified") else "⚠ unverified"
                    if c.get("verified"):
                        st.caption(f"{status} `{c['candidate']} | {c['section']} | L{c['line']}`: \"{c['text']}\"")
                    else:
                        st.caption(f"{status} `{c.get('candidate') or 'unknown'} | L{c['line']}`")

if prompt := st.chat_input("Ask a question or discuss the candidates..."):
    st.session_state.chat_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    analysis_ids = (
        [a["analysis_id"] for a in st.session_state.analyses]
        if include_context and "analyses" in st.session_state
        else None
    )

    api_messages = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.chat_messages
    ]

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                resp = httpx.post(
                    f"{API_URL}/chat",
                    json={
                        "messages": api_messages,
                        "model": chat_model,
                        "analysis_ids": analysis_ids,
                    },
                    timeout=60.0,
                )
                resp.raise_for_status()
                body = resp.json()
                reply = body["reply"]
                citations = body.get("citations", [])
                st.markdown(reply)
                if citations:
                    with st.expander("Verified Evidence Citations"):
                        for c in citations:
                            status = "✓" if c.get("verified") else "⚠ unverified"
                            if c.get("verified"):
                                st.caption(f"{status} `{c['candidate']} | {c['section']} | L{c['line']}`: \"{c['text']}\"")
                            else:
                                st.caption(f"{status} `{c.get('candidate') or 'unknown'} | L{c['line']}`")
                st.session_state.chat_messages.append(
                    {"role": "assistant", "content": reply, "citations": citations}
                )
            except httpx.HTTPStatusError as e:
                detail = e.response.text
                try:
                    detail = e.response.json().get("detail", detail)
                except Exception:
                    pass
                st.error(f"Chat failed: {detail}")
            except httpx.HTTPError as e:
                st.error(f"Chat request failed: {e}")
