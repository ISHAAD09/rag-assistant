import argparse

from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq

from rag_assistant.agent.graph import build_graph
from rag_assistant.agent.tools import build_tools
from rag_assistant.config import get_settings
from rag_assistant.memory.sqlite import create_checkpointer
from rag_assistant.retrieval.factory import build_retriever
from rag_assistant.observability import enable_tracing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--thread", default="default", help="conversation id")
    args = parser.parse_args()

    settings = get_settings()
    if enable_tracing(settings):
        print(f"LangSmith tracing on (project: {settings.langsmith_project})")
    llm = ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key.get_secret_value(),
        temperature=0,
    )
    checkpointer = create_checkpointer(settings.sqlite_path)
    graph = build_graph(
        llm, build_tools(build_retriever(settings)), checkpointer=checkpointer
    )
    config = {"configurable": {"thread_id": args.thread}, "recursion_limit": 12}

    print(f"Thread: {args.thread} | memory: {settings.sqlite_path} | type 'exit' to quit")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        try:
            result = graph.invoke({"messages": [HumanMessage(question)]}, config=config)
            print("\nAssistant:", result["messages"][-1].content)
        except Exception as exc:
            print(f"\n[error] {exc}")


if __name__ == "__main__":
    main()