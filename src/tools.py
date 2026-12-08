import time
from ddgs import DDGS


def search_web(query: str, max_results: int = 3) -> list[str]:
    """Search the web for free using ddgs and return formatted notes."""
    formatted_notes: list[str] = []
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))

        for item in results:
            title = item.get("title", "Untitled Source").strip()
            url = item.get("href", "").strip()
            snippet = item.get("body", "").strip()
            formatted_notes.append(
                f"Query: {query}\nTitle: {title}\nURL: {url}\nSummary: {snippet}"
            )

        time.sleep(0.6)
    except Exception as exc:
        formatted_notes.append(
            f"Query: {query}\nTitle: Search Error\nURL: \nSummary: Could not fetch results ({exc})"
        )

    if not formatted_notes:
        formatted_notes.append(
            f"Query: {query}\nTitle: No Results\nURL: \nSummary: No web results returned for this query."
        )

    return formatted_notes