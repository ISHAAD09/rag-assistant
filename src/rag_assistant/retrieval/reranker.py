from typing import Protocol

from rag_assistant.retrieval.base import Retriever, RetrievedChunk


class Scorer(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class CrossEncoderScorer:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model_name)

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        pairs = [(query, t) for t in texts]
        scores = self._model.predict(pairs, show_progress_bar=False)
        return [float(s) for s in scores]


class RerankingRetriever:
    def __init__(self, base: Retriever, scorer: Scorer, candidates: int = 20) -> None:
        self._base = base
        self._scorer = scorer
        self._candidates = candidates

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        pool = self._base.retrieve(query, k=self._candidates)
        if not pool:
            return []
        scores = self._scorer.score(query, [c.text for c in pool])
        ranked = sorted(zip(pool, scores), key=lambda pair: pair[1], reverse=True)[:k]
        return [
            RetrievedChunk(id=c.id, text=c.text, source=c.source, score=s)
            for c, s in ranked
        ]