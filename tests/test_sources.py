from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from rag_assistant.agent.graph import build_graph
from rag_assistant.agent.runner import ask, parse_sources
from rag_assistant.agent.tools import build_tools
from rag_assistant.retrieval.base import RetrievedChunk


class FakeRetriever:
    def retrieve(self, query: str, k: int = 5):
        return [
            RetrievedChunk(id="a-0", text="RAG adds retrieval.", source="rag.txt", score=1.0),
            RetrievedChunk(id="b-0", text="Vectors store embeddings.", source="vec.txt", score=0.9),
        ][:k]


class FakeLLM:
    def __init__(self, replies) -> None:
        self._replies = list(replies)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return self._replies.pop(0)


def tool_call(name: str, args: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "c1"}])


def make_graph(replies):
    return build_graph(
        FakeLLM(replies), build_tools(FakeRetriever()), checkpointer=MemorySaver()
    )


def test_parse_two_sources():
    content = (
        "[1] (source: rag.txt)\nRAG adds retrieval.\n\n"
        "[2] (source: vec.txt)\nVectors store embeddings."
    )
    sources = parse_sources(content)
    assert [s.file for s in sources] == ["rag.txt", "vec.txt"]
    assert sources[0].text == "RAG adds retrieval."
    assert sources[1].text == "Vectors store embeddings."


def test_parse_returns_empty_without_markers():
    assert parse_sources("No relevant passages found.") == []


def test_runner_returns_sources_for_document_search():
    graph = make_graph(
        [tool_call("search_documents", {"query": "rag"}), AIMessage(content="Answer.")]
    )
    reply = ask(graph, "What is RAG?", thread_id="t1")
    assert [s.file for s in reply.sources] == ["rag.txt", "vec.txt"]


def test_no_sources_for_other_tools():
    graph = make_graph(
        [tool_call("calculate", {"expression": "2+2"}), AIMessage(content="4")]
    )
    assert ask(graph, "2+2?", thread_id="t1").sources == []


def test_sources_only_from_current_turn():
    graph = make_graph(
        [
            tool_call("search_documents", {"query": "rag"}),
            AIMessage(content="Answer."),
            AIMessage(content="You're welcome."),
        ]
    )
    ask(graph, "What is RAG?", thread_id="t1")
    assert ask(graph, "Thanks!", thread_id="t1").sources == []