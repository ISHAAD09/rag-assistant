from rag_assistant.retrieval.base import Retriever, RetrievedChunk
from rag_assistant.retrieval.fusion import reciprocal_rank_fusion


class HybridRetriever:
    def __init__(
        self,
        retrievers: list[Retriever],
        candidates: int = 20,
        rrf_k: int = 60,
    ) -> None:
        self._retrievers = retrievers
        self._candidates = candidates
        self._rrf_k = rrf_k

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        rankings = [r.retrieve(query, k=self._candidates) for r in self._retrievers]
        return reciprocal_rank_fusion(rankings, self._rrf_k)[:k]