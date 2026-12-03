from rag_assistant.config import get_settings

MAX_CONTENT_CHARS = 500


def _default_client():
    from tavily import TavilyClient

    key = get_settings().tavily_api_key
    if key is None:
        return None
    return TavilyClient(api_key=key.get_secret_value())


def web_search(query: str, client=None, max_results: int = 3) -> str:
    """Search the web and return the top results with titles, links and snippets."""
    client = client or _default_client()
    if client is None:
        return "Error: TAVILY_API_KEY is not set."
    try:
        response = client.search(query=query, max_results=max_results)
    except Exception as exc:
        return f"Error searching the web: {exc}"
    results = response.get("results", [])
    if not results:
        return "No web results found."
    blocks = [
        f"[{i}] {r['title']} ({r['url']})\n{r['content'][:MAX_CONTENT_CHARS]}"
        for i, r in enumerate(results, start=1)
    ]
    return "\n\n".join(blocks)