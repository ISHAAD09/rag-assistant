from pathlib import Path

from rag_assistant.config import get_settings
from rag_assistant.ingestion.chunking import chunk_directory
from rag_assistant.retrieval.dense import DenseRetriever
from rag_assistant.retrieval.embeddings import SentenceTransformerEmbedder

RAW_DIR = Path("data/raw")


def main() -> None:
    settings = get_settings()
    chunks = chunk_directory(RAW_DIR)
    print(f"Chunks to index: {len(chunks)}")

    print(f"Loading embedding model: {settings.embedding_model}")
    embedder = SentenceTransformerEmbedder(settings.embedding_model)

    retriever = DenseRetriever(settings.chroma_dir, embedder)
    retriever.reset()
    retriever.add_chunks(chunks)
    print(f"Indexed: {retriever.count()} chunks in {settings.chroma_dir}")

    query = "What is retrieval-augmented generation?"
    print(f"\nTest query: {query}")
    for r in retriever.retrieve(query, k=3):
        print(f"  [{r.score:.3f}] {r.id}: {r.text[:100]}...")


if __name__ == "__main__":
    main()