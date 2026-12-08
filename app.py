import uuid
import streamlit as st
from langgraph.types import Command

from src.graph import build_research_graph

st.set_page_config(page_title="Autonomous Research Agent", layout="wide")
st.title("Autonomous Research Agent (LangGraph)")
st.caption("Planner -> Human-in-the-Loop Review -> Web Search -> Critic Loop -> Writer")


@st.cache_resource
def get_graph():
    """Compile and cache the LangGraph workflow once per server session."""
    return build_research_graph()


graph = get_graph()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "pending_interrupt" not in st.session_state:
    st.session_state.pending_interrupt = None
if "final_report" not in st.session_state:
    st.session_state.final_report = ""


def _inspect_graph_state(config: dict) -> None:
    """Check if the graph paused at an interrupt or reached completion."""
    snapshot = graph.get_state(config)
    st.session_state.final_report = snapshot.values.get("report", "")

    interrupt_payload = None
    if snapshot.tasks:
        for task in snapshot.tasks:
            if getattr(task, "interrupts", None):
                interrupt_payload = task.interrupts[0].value
                break

    st.session_state.pending_interrupt = interrupt_payload


topic = st.text_input(
    "Research Topic",
    placeholder="e.g., How agentic AI workflows are used in customer support",
)

col1, col2 = st.columns([1, 1])
with col1:
    start_clicked = st.button("1. Plan Research", type="primary", disabled=not topic.strip())
with col2:
    reset_clicked = st.button("Start New Topic")

if reset_clicked:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.pending_interrupt = None
    st.session_state.final_report = ""
    st.rerun()

config = {"configurable": {"thread_id": st.session_state.thread_id}}

if start_clicked and topic.strip():
    st.session_state.final_report = ""
    st.session_state.pending_interrupt = None
    with st.spinner("Planning research queries..."):
        graph.invoke(
            {
                "topic": topic.strip(),
                "objective": "",
                "queries": [],
                "notes": [],
                "revision_count": 0,
                "is_sufficient": False,
                "follow_up_query": "",
                "report": "",
            },
            config=config,
        )
    _inspect_graph_state(config)

if st.session_state.pending_interrupt:
    payload = st.session_state.pending_interrupt
    st.divider()
    st.subheader("Human-in-the-Loop Checkpoint")
    st.write(f"**Objective:** {payload.get('objective', '')}")
    st.info(payload.get("message", "Review or edit the queries below before searching."))

    raw_queries = payload.get("queries", [])
    edited_queries: list[str] = []
    for idx, query_text in enumerate(raw_queries):
        updated = st.text_input(
            f"Search Query {idx + 1}",
            value=query_text,
            key=f"query_input_{st.session_state.thread_id}_{idx}",
        )
        if updated.strip():
            edited_queries.append(updated.strip())

    if st.button("2. Approve & Run Research", type="primary"):
        with st.spinner("Searching the web, checking quality, and writing report..."):
            graph.invoke(Command(resume=edited_queries), config=config)
        _inspect_graph_state(config)

if st.session_state.final_report:
    st.divider()
    st.subheader("Generated Research Report")
    st.markdown(st.session_state.final_report)
    st.download_button(
        "Download Report (.md)",
        data=st.session_state.final_report,
        file_name="research_report.md",
        mime="text/markdown",
    )