from unittest.mock import patch
from langgraph.types import Command

from src.graph import build_research_graph, route_after_critic
from src.state import ResearchState
from src.tools import search_web


def test_route_after_critic_loops_once_when_gap_exists():
    state: ResearchState = {
        "topic": "Agentic AI",
        "objective": "Understand architectures",
        "queries": ["agentic ai architecture"],
        "notes": ["Initial note"],
        "revision_count": 1,
        "is_sufficient": False,
        "follow_up_query": "agentic ai memory systems",
        "report": "",
    }
    assert route_after_critic(state) == "researcher"


def test_route_after_critic_stops_at_revision_limit():
    state: ResearchState = {
        "topic": "Agentic AI",
        "objective": "Understand architectures",
        "queries": ["agentic ai architecture"],
        "notes": ["Initial note", "Follow-up note"],
        "revision_count": 2,
        "is_sufficient": False,
        "follow_up_query": "another query",
        "report": "",
    }
    assert route_after_critic(state) == "writer"


def test_search_web_handles_exceptions_gracefully():
    with patch("src.tools.DDGS", side_effect=RuntimeError("Network timeout")):
        notes = search_web("test query", max_results=2)

    assert len(notes) == 1
    assert "Search Error" in notes[0]
    assert "Network timeout" in notes[0]


def test_graph_pauses_at_human_review_and_resumes():
    fake_plan = type(
        "Plan",
        (),
        {
            "objective": "Summarize agentic AI trends",
            "sub_tasks": [
                type("Task", (), {"query": "agentic ai frameworks", "rationale": "Core tools"})()
            ],
        },
    )()

    with (
        patch("src.graph._get_llm") as mock_llm,
        patch("src.graph.search_web", return_value=["Title: Sample\nURL: https://example.com\nSummary: Fact"]),
    ):
        structured_planner = mock_llm.return_value.with_structured_output.return_value
        structured_planner.invoke.return_value = fake_plan

        critic_result = type(
            "Critic", (), {"is_sufficient": True, "follow_up_query": ""}
        )()
        mock_llm.return_value.with_structured_output.return_value.invoke.side_effect = [
            fake_plan,
            critic_result,
        ]
        mock_llm.return_value.invoke.return_value = type(
            "Msg", (), {"content": "# Report\n\nGrounded summary [Sample](https://example.com)."}
        )()

        graph = build_research_graph()
        config = {"configurable": {"thread_id": "test-thread-1"}}

        # 1. Runs planner and pauses at human_review
        graph.invoke(
            {
                "topic": "Agentic AI",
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
        paused_snapshot = graph.get_state(config)
        assert paused_snapshot.tasks

        # 2. Resumes with approved/edited query list and finishes report
        graph.invoke(Command(resume=["custom agentic ai query"]), config=config)
        final_snapshot = graph.get_state(config)
        assert final_snapshot.values["queries"] == ["custom agentic ai query"]
        assert "Grounded summary" in final_snapshot.values["report"]