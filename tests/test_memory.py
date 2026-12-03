from langchain_core.messages import AIMessage, HumanMessage

from rag_assistant.agent.graph import build_graph
from rag_assistant.agent.tools import build_tools
from rag_assistant.memory.sqlite import create_checkpointer


class FakeRetriever:
    def retrieve(self, query: str, k: int = 5):
        return []


class FakeLLM:
    def __init__(self, replies) -> None:
        self._replies = list(replies)
        self.seen = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.seen.append(list(messages))
        return self._replies.pop(0)


def make_graph(db_path, replies):
    llm = FakeLLM(replies)
    saver = create_checkpointer(db_path)
    graph = build_graph(llm, build_tools(FakeRetriever()), checkpointer=saver)
    return llm, saver, graph


def config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def contents(messages) -> list[str]:
    return [m.content for m in messages]


def test_memory_survives_restart(tmp_path):
    db = tmp_path / "memory.sqlite"

    _, saver1, graph1 = make_graph(db, [AIMessage(content="Nice to meet you.")])
    graph1.invoke({"messages": [HumanMessage("My favourite language is Rust.")]}, config("t1"))
    saver1.conn.close()  # simulate the program exiting

    llm2, saver2, graph2 = make_graph(db, [AIMessage(content="Rust.")])
    graph2.invoke({"messages": [HumanMessage("What is my favourite language?")]}, config("t1"))
    saver2.conn.close()

    seen = contents(llm2.seen[0])
    assert "My favourite language is Rust." in seen
    assert "Nice to meet you." in seen


def test_threads_are_isolated(tmp_path):
    db = tmp_path / "memory.sqlite"

    _, saver1, graph1 = make_graph(db, [AIMessage(content="Hi A.")])
    graph1.invoke({"messages": [HumanMessage("I am user A.")]}, config("thread-a"))
    saver1.conn.close()

    llm2, saver2, graph2 = make_graph(db, [AIMessage(content="Hi B.")])
    graph2.invoke({"messages": [HumanMessage("I am user B.")]}, config("thread-b"))
    saver2.conn.close()

    assert "I am user A." not in contents(llm2.seen[0])


def test_creates_missing_parent_folder(tmp_path):
    db = tmp_path / "nested" / "folder" / "memory.sqlite"
    saver = create_checkpointer(db)
    saver.conn.close()
    assert db.parent.exists()