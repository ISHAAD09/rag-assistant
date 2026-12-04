import json
import time
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq

from rag_assistant.agent.graph import build_graph
from rag_assistant.agent.tools import build_tools
from rag_assistant.config import get_settings
from rag_assistant.observability import enable_tracing
from rag_assistant.retrieval.factory import build_retriever

OUT = Path("eval_data/latency.json")

QUESTIONS = [
    "What is retrieval-augmented generation?",
    "How does RAG reduce hallucinations?",
    "What neural network architecture are large language models based on?",
    "What is a vector database used for?",
    "How does the transformer attention mechanism work?",
    "What is 15% of 2480?",
    "What is sqrt(144) + 2**8?",
    "What is the current price of MSFT?",
    "Who was Ada Lovelace?",
    "Hi, who are you?",
]


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1)))
    return ordered[index]


def tools_used(messages) -> list[str]:
    return [
        call["name"]
        for message in messages
        for call in (getattr(message, "tool_calls", None) or [])
    ]


def main() -> None:
    settings = get_settings()
    traced = enable_tracing(settings)
    llm = ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key.get_secret_value(),
        temperature=0,
    )
    graph = build_graph(llm, build_tools(build_retriever(settings)))

    # warm-up so model loading is not counted in the timings
    graph.invoke({"messages": [HumanMessage("Hello")]}, config={"recursion_limit": 12})

    runs = []
    for question in QUESTIONS:
        start = time.perf_counter()
        try:
            result = graph.invoke(
                {"messages": [HumanMessage(question)]},
                config={"recursion_limit": 12, "run_name": "benchmark"},
            )
            used = tools_used(result["messages"])
            error = None
        except Exception as exc:
            used, error = [], str(exc)[:150]
        seconds = time.perf_counter() - start
        runs.append({"question": question, "seconds": seconds, "tools": used, "error": error})
        status = "ERROR" if error else f"{seconds:.2f}s"
        print(f"{status:>8}  {used}  {question}")
        time.sleep(3)

    OUT.write_text(json.dumps(runs, indent=2), encoding="utf-8")
    good = [r["seconds"] for r in runs if r["error"] is None]
    print(f"\nTracing: {'on' if traced else 'off'} | successful runs: {len(good)}/{len(runs)}")
    if good:
        print(f"P50: {percentile(good, 50):.2f}s | P95: {percentile(good, 95):.2f}s")
        print(f"Mean: {sum(good) / len(good):.2f}s | Max: {max(good):.2f}s")


if __name__ == "__main__":
    main()