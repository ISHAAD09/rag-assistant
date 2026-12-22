import re
from pathlib import Path

from rag_assistant.ingestion.chunking import chunk_directory, chunk_text
from rag_assistant.retrieval.base import RetrievedChunk
from rag_assistant.retrieval.dense import DenseRetriever
from rag_assistant.retrieval.embeddings import Embedder
from rag_assistant.retrieval.fusion import reciprocal_rank_fusion
from rag_assistant.retrieval.sparse import BM25Retriever


class DocumentError(Exception):
    """Raised when an uploaded document cannot be added."""


def safe_stem(filename: str) -> str:
    """Reduce any file name to a safe lowercase name with no path parts."""
    stem = Path(filename).stem.lower()
    cleaned = re.sub(r"[^a-z0-9_-]+", "_", stem).strip("_")
    return cleaned or "document"


class UploadStore:
    def __init__(
        self,
        uploads_dir: Path,
        chroma_dir: Path,
        embedder: Embedder,
        reserved_names: set[str] | frozenset[str] = frozenset(),
        collection_name: str = "uploads",
    ) -> None:
        self._dir = Path(uploads_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._reserved = set(reserved_names)
        self._dense = DenseRetriever(chroma_dir, embedder, collection_name)
        self._chunks = chunk_directory(self._dir)
        self._sparse = BM25Retriever(self._chunks)
        # the text files are the source of truth: rebuild the vector index if they disagree
        if self._dense.count() != len(self._chunks):
            self._dense.reset()
            self._dense.add_chunks(self._chunks)

    def documents(self) -> list[str]:
        return sorted({c.source.removesuffix(".txt") for c in self._chunks})

    def add_document(self, filename: str, pages: list[str]) -> int:
        """Index a document and return how many chunks it produced."""
        stem = safe_stem(filename)
        if stem in self._reserved or stem in self.documents():
            raise DocumentError(
                f"A document named '{stem}' already exists. Rename the file and try again."
            )
        text = "\n\n".join(p for p in (page.strip() for page in pages) if p)
        new_chunks = chunk_text(text, f"{stem}.txt")
        if not new_chunks:
            raise DocumentError("The document has no usable text.")

        (self._dir / f"{stem}.txt").write_text(text, encoding="utf-8")
        self._dense.add_chunks(new_chunks)
        self._chunks.extend(new_chunks)
        self._sparse = BM25Retriever(self._chunks)
        return len(new_chunks)

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        if not self._chunks:
            return []
        rankings = [
            self._dense.retrieve(query, k=k),
            self._sparse.retrieve(query, k=k),
        ]
        return reciprocal_rank_fusion(rankings)[:k]