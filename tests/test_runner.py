from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from rag_assistant.agent.graph import build_graph
from rag_assistant.agent.runner import ask
from rag_assistant.agent.tools import build_tools


class FakeRetriever:
    def retrieve(self, query: str, k: int = 5):
        return []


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


def test_returns_answer_and_tools_used():
    graph = make_graph([tool_call("calculate", {"expression": "2+2"}), AIMessage(content="4")])
    reply = ask(graph, "What is 2+2?", thread_id="t1")
    assert reply.answer == "4"
    assert reply.tools == ["calculate"]


def test_direct_answer_has_no_tools():
    graph = make_graph([AIMessage(content="Hello!")])
    reply = ask(graph, "Hi", thread_id="t1")
    assert reply.answer == "Hello!"
    assert reply.tools == []


def test_tools_only_from_current_turn():
    graph = make_graph(
        [
            tool_call("calculate", {"expression": "2+2"}),
            AIMessage(content="4"),
            AIMessage(content="You're welcome."),
        ]
    )
    ask(graph, "What is 2+2?", thread_id="t1")
    second = ask(graph, "Thanks!", thread_id="t1")
    assert second.tools == []