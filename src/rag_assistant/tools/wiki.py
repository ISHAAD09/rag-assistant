import wikipediaapi

MAX_CHARS = 1500


def _default_client():
    return wikipediaapi.Wikipedia(
        user_agent="rag-assistant-learning-project (personal use)",
        language="en",
    )


def wikipedia_lookup(topic: str, client=None, max_chars: int = MAX_CHARS) -> str:
    """Return the Wikipedia summary for a topic."""
    client = client or _default_client()
    try:
        page = client.page(topic.strip())
        if not page.exists():
            return f"No Wikipedia page found for '{topic}'."
        summary = " ".join(page.summary.split())
        if len(summary) > max_chars:
            summary = summary[:max_chars].rsplit(" ", 1)[0] + "..."
        return f"{page.title}: {summary}"
    except Exception as exc:
        return f"Error looking up '{topic}': {exc}"