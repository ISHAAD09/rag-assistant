from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver

from rag_assistant.agent.graph import build_graph


@tool("current_events_search")
def fake_search(query: str) -> str:
    """Fake news search."""
    return "some news"


@tool("calculate")
def fake_calc(expression: str) -> str:
    """Fake calculator."""
    return "4"


TOOLS = [fake_search, fake_calc]


class RecordingLLM:
    """Scripted replies; records which tools were available on every call."""

    def __init__(self, replies) -> None:
        self._replies = list(replies)
        self.bound = []
        self.seen = []

    def bind_tools(self, tools):
        return _Bound(self, [t.name for t in tools])


class _Bound:
    def __init__(self, parent: RecordingLLM, names: list[str]) -> None:
        self._parent = parent
        self._names = names

    def invoke(self, messages):
        self._parent.bound.append(self._names)
        self._parent.seen.append(list(messages))
        return self._parent._replies.pop(0)


def call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def search(call_id: str) -> AIMessage:
    return call("current_events_search", {"query": "news"}, call_id)


def test_search_is_removed_after_two_calls():
    llm = RecordingLLM([search("a"), search("b"), AIMessage(content="done")])
    graph = build_graph(llm, TOOLS)
    graph.invoke({"messages": [HumanMessage("latest news?")]})

    assert "current_events_search" in llm.bound[0]
    assert "current_events_search" in llm.bound[1]
    assert "current_events_search" not in llm.bound[2]
    assert "calculate" in llm.bound[2]


def test_limit_hint_is_sent_once_exhausted():
    llm = RecordingLLM([search("a"), search("b"), AIMessage(content="done")])
    build_graph(llm, TOOLS).invoke({"messages": [HumanMessage("latest news?")]})

    assert "limit" in llm.seen[2][-1].content
    assert "limit" not in llm.seen[1][-1].content


def test_other_tools_are_not_limited():
    calc = lambda i: call("calculate", {"expression": "2+2"}, i)
    llm = RecordingLLM([calc("a"), calc("b"), calc("c"), AIMessage(content="done")])
    build_graph(llm, TOOLS).invoke({"messages": [HumanMessage("math")]})

    assert "calculate" in llm.bound[3]


def test_limit_resets_on_a_new_question():
    llm = RecordingLLM(
        [search("a"), search("b"), AIMessage(content="first"), AIMessage(content="second")]
    )
    graph = build_graph(llm, TOOLS, checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "t1"}}
    graph.invoke({"messages": [HumanMessage("news?")]}, config)
    graph.invoke({"messages": [HumanMessage("more news?")]}, config)

    assert "current_events_search" in llm.bound[3]