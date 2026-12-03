from rag_assistant.agent.tools import build_tools
from rag_assistant.retrieval.base import RetrievedChunk


class FakeRetriever:
    def __init__(self, chunks=None) -> None:
        self._chunks = chunks or []

    def retrieve(self, query: str, k: int = 5):
        return self._chunks[:k]


def tools_by_name(retriever):
    return {t.name: t for t in build_tools(retriever)}


def test_all_five_tools_are_registered():
    assert set(tools_by_name(FakeRetriever())) == {
        "search_documents",
        "wikipedia_lookup",
        "current_events_search",
        "get_stock_price",
        "calculate",
    }


def test_search_documents_includes_source_and_text():
    chunk = RetrievedChunk(id="a-0", text="RAG adds retrieval.", source="rag.txt", score=1.0)
    result = tools_by_name(FakeRetriever([chunk]))["search_documents"].invoke({"query": "rag"})
    assert "rag.txt" in result
    assert "RAG adds retrieval." in result


def test_search_documents_empty_result_message():
    result = tools_by_name(FakeRetriever())["search_documents"].invoke({"query": "x"})
    assert result == "No relevant passages found."


def test_calculate_tool_runs_calculator():
    assert tools_by_name(FakeRetriever())["calculate"].invoke({"expression": "6*7"}) == "42"