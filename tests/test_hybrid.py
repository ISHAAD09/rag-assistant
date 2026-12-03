from rag_assistant.retrieval.base import RetrievedChunk
from rag_assistant.retrieval.hybrid import HybridRetriever


def rc(id_: str) -> RetrievedChunk:
    return RetrievedChunk(id=id_, text=id_, source="a.txt", score=0.0)


class FakeRetriever:
    def __init__(self, ids: list[str]) -> None:
        self._ids = ids
        self.last_k = None

    def retrieve(self, query: str, k: int = 5):
        self.last_k = k
        return [rc(i) for i in self._ids][:k]


def test_merges_both_retrievers_and_limits_k():
    hybrid = HybridRetriever([FakeRetriever(["a", "b", "c"]), FakeRetriever(["c", "d"])])
    results = hybrid.retrieve("q", k=2)
    assert len(results) == 2
    assert results[0].id == "c"  # appears in both lists


def test_asks_each_retriever_for_candidate_pool():
    fake = FakeRetriever(["a"])
    HybridRetriever([fake], candidates=20).retrieve("q", k=3)
    assert fake.last_k == 20