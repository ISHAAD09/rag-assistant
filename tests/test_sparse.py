from rag_assistant.ingestion.chunking import Chunk
from rag_assistant.retrieval.sparse import BM25Retriever


def make_chunks() -> list[Chunk]:
    texts = [
        "apple banana fruit salad",
        "car engine motor repair",
        "ocean waves water tide",
        "mountain snow peak climb",
    ]
    return [
        Chunk(id=f"a-{i:04d}", text=t, source="a.txt", index=i)
        for i, t in enumerate(texts)
    ]


def test_keyword_match_ranks_first():
    results = BM25Retriever(make_chunks()).retrieve("engine", k=2)
    assert results[0].id == "a-0001"


def test_no_match_returns_nothing():
    assert BM25Retriever(make_chunks()).retrieve("zebra") == []


def test_empty_corpus_returns_nothing():
    assert BM25Retriever([]).retrieve("anything") == []