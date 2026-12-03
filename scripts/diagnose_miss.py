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
KEYWORD = "hallucinations"  # picks the question to diagnose


def norm(text: str) -> str:
    return " ".join(text.split())


def rank_of(evidence: str, results) -> str:
    for i, r in enumerate(results, start=1):
        if evidence in norm(r.text):
            return f"rank {i}"
    return f"not in top {len(results)}"


def main() -> None:
    settings = get_settings()
    item = next(i for i in load_dataset(GOLDEN) if KEYWORD in i.question)
    evidence = norm(item.evidence)
    print("Question:", item.question)
    print("Evidence:", item.evidence, "\n")

    chunks = chunk_directory(RAW_DIR)
    dense = DenseRetriever(settings.chroma_dir, SentenceTransformerEmbedder(settings.embedding_model))
    sparse = BM25Retriever(chunks)
    hybrid = HybridRetriever([dense, sparse], candidates=20)
    scorer = CrossEncoderScorer(settings.reranker_model)
    reranked = RerankingRetriever(hybrid, scorer, candidates=20)

    print("dense  :", rank_of(evidence, dense.retrieve(item.question, k=50)))
    print("bm25   :", rank_of(evidence, sparse.retrieve(item.question, k=50)))
    print("hybrid :", rank_of(evidence, hybrid.retrieve(item.question, k=40)))
    final = reranked.retrieve(item.question, k=20)
    print("rerank :", rank_of(evidence, final))

    print("\nTop 3 after rerank:")
    for r in final[:3]:
        print(f"  [{r.score:.2f}] {r.id}: {r.text[:110]!r}")


if __name__ == "__main__":
    main()