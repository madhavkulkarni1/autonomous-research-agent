import os
from typing import Literal
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

from src.state import QualityCheck, ResearchPlan, ResearchState
from src.tools import search_web

load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"


def _get_llm(temperature: float = 0.2) -> ChatGoogleGenerativeAI:
    """Create a Gemini chat client using GEMINI_API_KEY from .env."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")
    return ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        temperature=temperature,
        google_api_key=api_key,
    )


def planner_node(state: ResearchState) -> dict:
    """Manager: break the topic into 3 focused search queries."""
    llm = _get_llm(temperature=0.2).with_structured_output(ResearchPlan)
    plan: ResearchPlan = llm.invoke(
        "Create a clear research objective and 3 distinct, non-overlapping "
        f"web search queries for this topic:\n\nTopic: {state['topic']}"
    )
    queries = [task.query.strip() for task in plan.sub_tasks if task.query.strip()]
    return {
        "objective": plan.objective,
        "queries": queries,
        "revision_count": 0,
        "follow_up_query": "",
    }


def human_review_node(state: ResearchState) -> dict:
    """Pause the graph so the user can approve or edit the search queries."""
    approved_queries = interrupt(
        {
            "objective": state["objective"],
            "queries": state["queries"],
            "message": "Review or edit the search queries before searching the web.",
        }
    )

    if isinstance(approved_queries, list):
        cleaned = [str(q).strip() for q in approved_queries if str(q).strip()]
        if cleaned:
            return {"queries": cleaned, "revision_count": 0}

    return {"revision_count": 0}


def researcher_node(state: ResearchState) -> dict:
    """Researcher: run web searches and append notes to shared state."""
    follow_up = state.get("follow_up_query", "").strip()
    target_queries = [follow_up] if follow_up else state.get("queries", [])

    gathered_notes: list[str] = []
    for query in target_queries:
        gathered_notes.extend(search_web(query, max_results=3))

    current_revisions = state.get("revision_count", 0)
    return {
        "notes": gathered_notes,
        "revision_count": current_revisions + 1,
        "follow_up_query": "",
    }


def critic_node(state: ResearchState) -> dict:
    """Checker: decide if gathered notes are enough or need one follow-up query."""
    llm = _get_llm(temperature=0.1).with_structured_output(QualityCheck)
    combined_notes = "\n\n".join(state.get("notes", []))[:12000]

    check: QualityCheck = llm.invoke(
        f"Topic: {state['topic']}\n"
        f"Objective: {state['objective']}\n\n"
        f"Gathered Notes:\n{combined_notes}\n\n"
        "Decide if these notes are sufficient to write a thorough, accurate report. "
        "If not sufficient, provide a single targeted follow_up_query to fill the gap."
    )
    return {
        "is_sufficient": check.is_sufficient,
        "follow_up_query": check.follow_up_query.strip(),
    }


def route_after_critic(state: ResearchState) -> Literal["researcher", "writer"]:
    """Loop back to researcher at most once if gaps remain; otherwise write report."""
    has_gap = not state.get("is_sufficient", True)
    has_follow_up = bool(state.get("follow_up_query", "").strip())
    under_limit = state.get("revision_count", 0) < 2

    if has_gap and has_follow_up and under_limit:
        return "researcher"
    return "writer"


def writer_node(state: ResearchState) -> dict:
    """Writer: produce a structured Markdown report grounded in gathered notes."""
    llm = _get_llm(temperature=0.3)
    combined_notes = "\n\n".join(state.get("notes", []))[:14000]

    response = llm.invoke(
        f"Write a clear, structured Markdown research report on '{state['topic']}'.\n"
        f"Objective: {state['objective']}\n\n"
        "Rules:\n"
        "- Use ONLY facts supported by the notes below.\n"
        "- Include clickable Markdown links [Title](URL) when citing sources.\n"
        "- End with a short 'Limitations & Gaps' section.\n\n"
        f"Notes:\n{combined_notes}"
    )
    report_text = (
        response.content if isinstance(response.content, str) else str(response.content)
    )
    return {"report": report_text}


def build_research_graph():
    """Compile the StateGraph with InMemorySaver checkpointer for pauses."""
    builder = StateGraph(ResearchState)

    builder.add_node("planner", planner_node)
    builder.add_node("human_review", human_review_node)
    builder.add_node("researcher", researcher_node)
    builder.add_node("critic", critic_node)
    builder.add_node("writer", writer_node)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "human_review")
    builder.add_edge("human_review", "researcher")
    builder.add_edge("researcher", "critic")
    builder.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "researcher": "researcher",
            "writer": "writer",
        },
    )
    builder.add_edge("writer", END)

    checkpointer = InMemorySaver()
    return builder.compile(checkpointer=checkpointer)