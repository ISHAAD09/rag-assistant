import asyncio
import json
import math
import re
import time
from pathlib import Path

from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextPrecision, ContextRecall

from rag_assistant.config import get_settings
from rag_assistant.evaluation.dataset import load_dataset
from rag_assistant.ingestion.chunking import chunk_directory
from rag_assistant.retrieval.dense import DenseRetriever
from rag_assistant.retrieval.embeddings import SentenceTransformerEmbedder
from rag_assistant.retrieval.hybrid import HybridRetriever
from rag_assistant.retrieval.reranker import CrossEncoderScorer, RerankingRetriever
from rag_assistant.retrieval.sparse import BM25Retriever

GOLDEN = Path("eval_data/golden.json")
RESULTS = Path("eval_data/ragas_results.json")
GROQ_URL = "https://api.groq.com/openai/v1"
K = 5
MIN_GAP = 8.0       # seconds between judge calls (raise if you still get 429s)
RETRIES = 5
MAX_WAIT = 150      # if Groq asks us to wait longer than this, stop and resume later


class QuotaExhausted(Exception):
    pass


_last_call = 0.0


async def pace() -> None:
    global _last_call
    gap = MIN_GAP - (time.monotonic() - _last_call)
    if gap > 0:
        await asyncio.sleep(gap)
    _last_call = time.monotonic()


def wait_from_error(exc: Exception) -> float | None:
    match = re.search(
        r"try again in\s+(?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?", str(exc)
    )
    if not match or not any(match.groups()):
        return None
    hours, minutes, seconds = match.groups()
    return int(hours or 0) * 3600 + int(minutes or 0) * 60 + float(seconds or 0)


async def score(make_call) -> float | None:
    for attempt in range(RETRIES):
        await pace()
        try:
            result = await make_call()
            value = float(result.value)
            return None if math.isnan(value) else value
        except Exception as exc:
            wait = wait_from_error(exc)
            if wait is None:
                wait = 15 * (attempt + 1)
            if wait > MAX_WAIT:
                raise QuotaExhausted(f"Groq asks to wait {wait / 60:.0f} min") from exc
            print(f"    retry {attempt + 1}/{RETRIES} in {wait + 2:.0f}s: {str(exc)[:90]}")
            await asyncio.sleep(wait + 2)
    return None


def load_results() -> dict:
    if RESULTS.exists():
        return json.loads(RESULTS.read_text(encoding="utf-8"))
    return {}


def save_results(results: dict) -> None:
    RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")


def is_done(entry: dict | None) -> bool:
    return bool(entry) and entry["precision"] is not None and entry["recall"] is not None


def mean(entries: list[dict], key: str) -> float:
    values = [e[key] for e in entries if e[key] is not None]
    return sum(values) / len(values) if values else float("nan")


def print_summary(results: dict, total: int) -> None:
    print(f"\n{'pipeline':<16}{'precision':>10}{'recall':>10}{'scored':>10}")
    for name, rows in results.items():
        entries = list(rows.values())
        scored = sum(1 for e in entries if is_done(e))
        print(
            f"{name:<16}{mean(entries, 'precision'):>10.3f}"
            f"{mean(entries, 'recall'):>10.3f}{f'{scored}/{total}':>10}"
        )


async def main() -> None:
    settings = get_settings()
    items = load_dataset(GOLDEN)
    chunks = chunk_directory(settings.raw_dir)

    dense = DenseRetriever(
        settings.chroma_dir, SentenceTransformerEmbedder(settings.embedding_model)
    )
    sparse = BM25Retriever(chunks)
    hybrid = HybridRetriever([dense, sparse], candidates=20)
    reranked = RerankingRetriever(
        hybrid, CrossEncoderScorer(settings.reranker_model), candidates=20
    )
    pipelines = {"dense": dense, "hybrid": hybrid, "hybrid+rerank": reranked}

    client = AsyncOpenAI(
        api_key=settings.groq_api_key.get_secret_value(), base_url=GROQ_URL
    )
    llm = llm_factory(settings.groq_model, provider="openai", client=client)
    precision = ContextPrecision(llm=llm)
    recall = ContextRecall(llm=llm)

    results = load_results()
    print(f"Questions: {len(items)} | top-{K} | judge: {settings.groq_model}")

    try:
        for name, retriever in pipelines.items():
            rows = results.setdefault(name, {})
            print(f"\n== {name} ==")
            for index, item in enumerate(items):
                key = str(index)
                if is_done(rows.get(key)):
                    continue
                contexts = [c.text for c in retriever.retrieve(item.question, k=K)]
                p = await score(
                    lambda: precision.ascore(
                        user_input=item.question,
                        reference=item.ground_truth,
                        retrieved_contexts=contexts,
                    )
                )
                r = await score(
                    lambda: recall.ascore(
                        user_input=item.question,
                        retrieved_contexts=contexts,
                        reference=item.ground_truth,
                    )
                )
                rows[key] = {"question": item.question, "precision": p, "recall": r}
                save_results(results)
                print(f"  [{index + 1}/{len(items)}] precision={p} recall={r}")
    except QuotaExhausted as exc:
        print(f"\nSTOPPED: {exc}. Progress is saved. Run the script again later to resume.")

    print_summary(results, len(items))
    print(f"\nPer-question scores saved to {RESULTS}")


if __name__ == "__main__":
    asyncio.run(main())