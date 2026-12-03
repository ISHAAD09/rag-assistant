from langchain_core.messages import AIMessage, HumanMessage

from rag_assistant.agent.graph import build_graph
from rag_assistant.agent.tools import build_tools


class FakeRetriever:
    def retrieve(self, query: str, k: int = 5):
        return []


class FakeLLM:
    """Returns scripted replies in order and records what it was shown."""

    def __init__(self, replies) -> None:
        self._replies = list(replies)
        self.seen = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.seen.append(messages)
        return self._replies.pop(0)


def tool_call(name: str, args: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "call_1"}])


def run(replies, question: str):
    llm = FakeLLM(replies)
    graph = build_graph(llm, build_tools(FakeRetriever()))
    result = graph.invoke({"messages": [HumanMessage(question)]})
    return llm, result["messages"]


def test_direct_answer_without_tools():
    _, messages = run([AIMessage(content="Hello!")], "Hi")
    assert messages[-1].content == "Hello!"
    assert len(messages) == 2


def test_tool_call_is_executed_and_result_fed_back():
    llm, messages = run(
        [tool_call("calculate", {"expression": "2+2"}), AIMessage(content="The answer is 4.")],
        "What is 2+2?",
    )
    assert messages[2].content == "4"
    assert messages[-1].content == "The answer is 4."
    assert len(llm.seen) == 2  # agent ran twice: before and after the tool


def test_system_prompt_is_sent_first():
    llm, _ = run([AIMessage(content="ok")], "Hi")
    assert llm.seen[0][0].type == "system"