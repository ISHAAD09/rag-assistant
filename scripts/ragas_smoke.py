import asyncio
from pathlib import Path

from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextPrecision, ContextRecall

from rag_assistant.config import get_settings
from rag_assistant.evaluation.dataset import load_dataset
from rag_assistant.retrieval.factory import build_retriever

GOLDEN = Path("eval_data/golden.json")
GROQ_URL = "https://api.groq.com/openai/v1"


async def main() -> None:
    settings = get_settings()
    client = AsyncOpenAI(
        api_key=settings.groq_api_key.get_secret_value(), base_url=GROQ_URL
    )
    llm = llm_factory(settings.groq_model, provider="openai", client=client)
    precision = ContextPrecision(llm=llm)
    recall = ContextRecall(llm=llm)

    item = load_dataset(GOLDEN)[0]
    retriever = build_retriever(settings)
    contexts = [c.text for c in retriever.retrieve(item.question, k=5)]

    print("Question:", item.question)
    print("Contexts retrieved:", len(contexts))

    p = await precision.ascore(
        user_input=item.question,
        reference=item.ground_truth,
        retrieved_contexts=contexts,
    )
    r = await recall.ascore(
        user_input=item.question,
        retrieved_contexts=contexts,
        reference=item.ground_truth,
    )
    print("Context Precision:", p.value)
    print("Context Recall   :", r.value)


if __name__ == "__main__":
    asyncio.run(main())