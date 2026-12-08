from typing import TypedDict, List, Annotated
import operator
from pydantic import BaseModel, Field


# 1. Structured output formats (the neat "labeled forms" the AI must fill out)
class SubTask(BaseModel):
    query: str = Field(description="Targeted web search query.")
    rationale: str = Field(description="Why this search is needed.")


class ResearchPlan(BaseModel):
    objective: str = Field(description="Refined goal of the research.")
    sub_tasks: List[SubTask] = Field(
        description="3 focused web search queries covering different angles."
    )


class QualityCheck(BaseModel):
    is_sufficient: bool = Field(
        description="True if gathered notes are enough to write a complete report."
    )
    follow_up_query: str = Field(
        default="",
        description="One targeted search query to fill any missing gap, or empty if sufficient.",
    )


# 2. The Shared Notebook (State) passed between every box in LangGraph
class ResearchState(TypedDict):
    topic: str                                              # What the user asked to research
    objective: str                                          # Refined research goal
    queries: List[str]                                      # Search queries (editable by you!)
    notes: Annotated[List[str], operator.add]               # Collected search results (appends new notes)
    revision_count: int                                     # Safety counter so loops never run forever
    is_sufficient: bool                                     # Checker's pass/fail decision
    follow_up_query: str                                    # Extra query if Checker finds a gap
    report: str                                             # Final written Markdown report