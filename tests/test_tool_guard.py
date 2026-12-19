import pytest
from langchain_core.messages import AIMessage, HumanMessage

from rag_assistant.agent.graph import FALLBACK_ANSWER, build_graph
from rag_assistant.agent.tools import build_tools

BAD_CALL = Exception(
    "Error code: 400 - Tool call validation failed: missing properties: 'query' (tool_use_failed)"
)


class FakeRetriever:
    def retrieve(self, query: str, k: int = 5):
        return []


class FakeLLM:
    """Replays scripted items in order; an Exception item is raised instead of returned."""

    def __init__(self, items) -> None:
        self._items = list(items)
        self.seen = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.seen.append(list(messages))
        item = self._items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def run(items):
    llm = FakeLLM(items)
    graph = build_graph(llm, build_tools(FakeRetriever()))
    result = graph.invoke({"messages": [HumanMessage("Hi")]})
    return llm, result["messages"]


def test_retries_once_after_malformed_tool_call():
    llm, messages = run([BAD_CALL, AIMessage(content="Recovered.")])
    assert messages[-1].content == "Recovered."
    assert len(llm.seen) == 2


def test_retry_includes_a_hint_but_first_call_does_not():
    llm, _ = run([BAD_CALL, AIMessage(content="ok")])
    assert "malformed" not in llm.seen[0][-1].content
    assert "malformed" in llm.seen[1][-1].content


def test_falls_back_after_repeated_failures():
    llm, messages = run([BAD_CALL, BAD_CALL])
    assert messages[-1].content == FALLBACK_ANSWER
    assert len(llm.seen) == 2


def test_other_errors_are_not_swallowed():
    with pytest.raises(RuntimeError):
        run([RuntimeError("network down")])