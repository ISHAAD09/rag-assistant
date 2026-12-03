from rag_assistant.retrieval.base import RetrievedChunk
from rag_assistant.retrieval.reranker import RerankingRetriever


def rc(id_: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(id=id_, text=text, source="a.txt", score=0.0)


class FakeBase:
    def __init__(self, pool: list[RetrievedChunk]) -> None:
        self._pool = pool
        self.last_k = None

    def retrieve(self, query: str, k: int = 5):
        self.last_k = k
        return self._pool[:k]


class LengthScorer:
    """Scores a text by its length, so the longest text should rank first."""

    def __init__(self) -> None:
        self.calls = 0

    def score(self, query: str, texts: list[str]) -> list[float]:
        self.calls += 1
        return [float(len(t)) for t in texts]


def test_reorders_by_scorer():
    base = FakeBase([rc("a", "x"), rc("b", "xxxxx"), rc("c", "xxx")])
    results = RerankingRetriever(base, LengthScorer()).retrieve("q", k=3)
    assert [r.id for r in results] == ["b", "c", "a"]


def test_limits_to_k():
    base = FakeBase([rc("a", "x"), rc("b", "xx"), rc("c", "xxx")])
    assert len(RerankingRetriever(base, LengthScorer()).retrieve("q", k=2)) == 2


def test_asks_base_for_candidate_pool():
    base = FakeBase([rc("a", "x")])
    RerankingRetriever(base, LengthScorer(), candidates=20).retrieve("q", k=3)
    assert base.last_k == 20


def test_empty_pool_skips_scorer():
    scorer = LengthScorer()
    assert RerankingRetriever(FakeBase([]), scorer).retrieve("q") == []
    assert scorer.calls == 0