from pathlib import Path

from rag_assistant.config import get_settings
from rag_assistant.evaluation.dataset import load_dataset
from rag_assistant.retrieval.dense import DenseRetriever
from rag_assistant.retrieval.embeddings import SentenceTransformerEmbedder

GOLDEN = Path("eval_data/golden.json")
KS = [1, 3, 5]


def norm(text: str) -> str:
    return " ".join(text.split())


def main() -> None:
    settings = get_settings()
    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    retriever = DenseRetriever(settings.chroma_dir, embedder)
    items = load_dataset(GOLDEN)

    hits = {k: 0 for k in KS}
    misses_at_5: list[str] = []
    for item in items:
        evidence = norm(item.evidence)
        results = retriever.retrieve(item.question, k=max(KS))
        found_rank = next(
            (i + 1 for i, r in enumerate(results) if evidence in norm(r.text)), None
        )
        for k in KS:
            if found_rank is not None and found_rank <= k:
                hits[k] += 1
        if found_rank is None:
            misses_at_5.append(item.question)

    print(f"Dense retrieval over {len(items)} questions")
    for k in KS:
        print(f"  Hit@{k}: {hits[k]}/{len(items)} = {hits[k] / len(items):.2f}")
    for q in misses_at_5:
        print("  MISS@5:", q)


if __name__ == "__main__":
    main()