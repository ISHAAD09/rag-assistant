from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq

from rag_assistant.agent.graph import build_graph
from rag_assistant.agent.tools import build_tools
from rag_assistant.config import get_settings
from rag_assistant.retrieval.factory import build_retriever

CASES = [
    ("How does retrieval-augmented generation reduce hallucinations?", "search_documents"),
    ("What is 15% of 2480?", "calculate"),
    ("What is the current price of AAPL?", "get_stock_price"),
    ("Who was Alan Turing?", "wikipedia_lookup"),
    ("What are the latest AI news headlines this week?", "current_events_search"),
    ("Hi, who are you?", None),
]


def tools_used(messages) -> list[str]:
    names = []
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            names.append(call["name"])
    return names


def main() -> None:
    settings = get_settings()
    llm = ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key.get_secret_value(),
        temperature=0,
    )
    graph = build_graph(llm, build_tools(build_retriever(settings)))

    passed = 0
    for question, expected in CASES:
        result = graph.invoke(
            {"messages": [HumanMessage(question)]}, config={"recursion_limit": 12}
        )
        used = tools_used(result["messages"])
        ok = (expected in used) if expected else (not used)
        passed += ok
        print(f"\nQ       : {question}")
        print(f"Expected: {expected} | Used: {used} | {'PASS' if ok else 'FAIL'}")
        print(f"Answer  : {result['messages'][-1].content[:300]}")

    print(f"\nRouting: {passed}/{len(CASES)} correct")


if __name__ == "__main__":
    main()