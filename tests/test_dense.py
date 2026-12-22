import math

import pytest

from rag_assistant.ingestion.chunking import Chunk
from rag_assistant.retrieval.dense import DenseRetriever

VOCAB = ["apple", "banana", "car", "engine"]


class FakeEmbedder:
    def _vec(self, text: str) -> list[float]:
        counts = [float(text.lower().split().count(w)) for w in VOCAB]
        norm = math.sqrt(sum(c * c for c in counts)) or 1.0
        return [c / norm for c in counts]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def make_chunks() -> list[Chunk]:
    return [
        Chunk(id="a-0000", text="apple apple banana", source="a.txt", index=0),
        Chunk(id="a-0001", text="car engine car", source="a.txt", index=1),
        Chunk(id="a-0002", text="banana banana", source="a.txt", index=2),
    ]


@pytest.fixture
def retriever(tmp_path):
    r = DenseRetriever(tmp_path / "chroma", FakeEmbedder())
    r.add_chunks(make_chunks())
    return r


def test_most_similar_chunk_ranks_first(retriever):
    results = retriever.retrieve("car engine", k=2)
    assert results[0].id == "a-0001"
    assert results[0].source == "a.txt"


def test_returns_at_most_k(retriever):
    assert len(retriever.retrieve("apple", k=2)) == 2


def test_empty_index_returns_nothing(tmp_path):
    r = DenseRetriever(tmp_path / "chroma", FakeEmbedder())
    assert r.retrieve("apple") == []


def test_index_persists_across_instances(tmp_path):
    first = DenseRetriever(tmp_path / "chroma", FakeEmbedder())
    first.add_chunks(make_chunks())
    second = DenseRetriever(tmp_path / "chroma", FakeEmbedder())
    assert second.count() == 3


def test_reset_clears_index(retriever):
    retriever.reset()
    assert retriever.count() == 0

def test_k_larger_than_index_returns_everything(retriever):
    assert len(retriever.retrieve("apple", k=50)) == 3