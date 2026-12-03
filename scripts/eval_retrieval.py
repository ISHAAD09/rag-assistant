from pathlib import Path

from rag_assistant.config import get_settings
from rag_assistant.evaluation.dataset import load_dataset
from rag_assistant.ingestion.chunking import chunk_directory
from rag_assistant.retrieval.dense import DenseRetriever
from rag_assistant.retrieval.embeddings import SentenceTransformerEmbedder
from rag_assistant.retrieval.hybrid import HybridRetriever
from rag_assistant.retrieval.reranker import CrossEncoderScorer, RerankingRetriever
from rag_assistant.retrieval.sparse import BM25Retriever

RAW_DIR = Path("data/raw")
GOLDEN = Path("eval_data/golden.json")
KS = [1, 3, 5]


def norm(text: str) -> str:
    return " ".join(text.split())


def evaluate(name: str, retriever, items) -> None:
    hits = {k: 0 for k in KS}
    misses: list[str] = []
    for item in items:
        evidence = norm(item.evidence)
        results = retriever.retrieve(item.question, k=max(KS))
        rank = next(
            (i + 1 for i, r in enumerate(results) if evidence in norm(r.text)), None
        )
        for k in KS:
            if rank is not None and rank <= k:
                hits[k] += 1
        if rank is None:
            misses.append(item.question)

    n = len(items)
    row = "  ".join(f"Hit@{k}={hits[k] / n:.2f} ({hits[k]}/{n})" for k in KS)
    print(f"{name:<8} {row}")
    for q in misses:
        print(f"           MISS@5: {q}")


def main() -> None:
    settings = get_settings()
    items = load_dataset(GOLDEN)
    chunks = chunk_directory(RAW_DIR)

    dense = DenseRetriever(settings.chroma_dir, SentenceTransformerEmbedder(settings.embedding_model))
    sparse = BM25Retriever(chunks)
    hybrid = HybridRetriever([dense, sparse])
    scorer = CrossEncoderScorer(settings.reranker_model)
    reranked = RerankingRetriever(hybrid, scorer, candidates=20)

    print(f"Questions: {len(items)} | Chunks: {len(chunks)}\n")
    evaluate("dense", dense, items)
    evaluate("bm25", sparse, items)
    evaluate("hybrid", hybrid, items)
    evaluate("rerank", reranked, items)


if __name__ == "__main__":
    main()