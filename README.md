# Autonomous Research Agent

An autonomous research agent built with LangGraph, Google Gemini (`gemini-3.5-flash-lite`), DuckDuckGo Search (`ddgs`), Pydantic, and Streamlit.

## Workflow
`START -> planner -> human_review (pause/edit queries) -> researcher -> critic -> writer -> END`

## Run Locally
1. Activate virtual environment: `.venv\Scripts\activate`
2. Install requirements: `python -m pip install -r requirements.txt`
3. Add `GEMINI_API_KEY` to `.env`
4. Start UI: `streamlit run app.py`
5. Run tests: `python -m pytest -v`