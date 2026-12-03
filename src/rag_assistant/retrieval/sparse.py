import re

from rank_bm25 import BM25Okapi

from rag_assistant.ingestion.chunking import Chunk
from rag_assistant.retrieval.base import RetrievedChunk

_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = list(chunks)
        corpus = [tokenize(c.text) for c in self._chunks]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [
            RetrievedChunk(
                id=self._chunks[i].id,
                text=self._chunks[i].text,
                source=self._chunks[i].source,
                score=float(scores[i]),
            )
            for i in ranked
            if scores[i] > 0
        ]