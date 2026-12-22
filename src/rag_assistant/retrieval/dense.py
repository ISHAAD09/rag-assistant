from pathlib import Path

import chromadb

from rag_assistant.ingestion.chunking import Chunk
from rag_assistant.retrieval.base import RetrievedChunk
from rag_assistant.retrieval.embeddings import Embedder

BATCH_SIZE = 128


class DenseRetriever:
    def __init__(
        self,
        persist_dir: Path,
        embedder: Embedder,
        collection_name: str = "chunks",
    ) -> None:
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._embedder = embedder
        self._name = collection_name
        self._collection = self._open()

    def _open(self):
        return self._client.get_or_create_collection(
            name=self._name, metadata={"hnsw:space": "cosine"}
        )

    def reset(self) -> None:
        self._client.delete_collection(self._name)
        self._collection = self._open()

    def count(self) -> int:
        return self._collection.count()

    def add_chunks(self, chunks: list[Chunk]) -> None:
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            self._collection.upsert(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                embeddings=self._embedder.embed_documents([c.text for c in batch]),
                metadatas=[{"source": c.source, "index": c.index} for c in batch],
            )

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        if self.count() == 0:
            return []
        result = self._collection.query(
            query_embeddings=[self._embedder.embed_query(query)],
            n_results=min(k, self.count()),
        )
        return [
            RetrievedChunk(id=id_, text=text, source=meta["source"], score=1.0 - dist)
            for id_, text, meta, dist in zip(
                result["ids"][0],
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
            )
        ]