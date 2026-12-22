import math

import pytest

from rag_assistant.retrieval.base import RetrievedChunk
from rag_assistant.retrieval.hybrid import HybridRetriever
from rag_assistant.retrieval.uploads import DocumentError, UploadStore

VOCAB = ["apple", "banana", "car", "engine"]
FRUIT = "apple apple banana fruit salad with apple slices and banana"
CARS = "car engine repair car engine oil change and car wash"


class FakeEmbedder:
    def _vec(self, text: str) -> list[float]:
        counts = [float(text.lower().split().count(w)) for w in VOCAB]
        norm = math.sqrt(sum(c * c for c in counts)) or 1.0
        return [c / norm for c in counts]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeWiki:
    def retrieve(self, query: str, k: int = 5):
        return [RetrievedChunk(id="w-0", text="wiki about apple", source="wiki.txt", score=1.0)]


def make_store(tmp_path, reserved=frozenset()) -> UploadStore:
    return UploadStore(
        tmp_path / "uploads", tmp_path / "chroma", FakeEmbedder(), reserved_names=reserved
    )


def test_added_document_is_searchable(tmp_path):
    store = make_store(tmp_path)
    store.add_document("doc_a.pdf", [FRUIT])
    store.add_document("doc_b.pdf", [CARS])
    results = store.retrieve("engine", k=2)
    assert results[0].source == "doc_b.txt"


def test_documents_survive_restart(tmp_path):
    first = make_store(tmp_path)
    first.add_document("doc_a.pdf", [FRUIT])
    first.add_document("doc_b.pdf", [CARS])

    second = make_store(tmp_path)
    assert second.documents() == ["doc_a", "doc_b"]
    assert second.retrieve("engine", k=2)[0].source == "doc_b.txt"


def test_duplicate_name_is_rejected(tmp_path):
    store = make_store(tmp_path)
    store.add_document("doc_a.pdf", [FRUIT])
    with pytest.raises(DocumentError, match="already exists"):
        store.add_document("doc_a.pdf", [CARS])


def test_reserved_name_is_rejected(tmp_path):
    store = make_store(tmp_path, reserved={"transformer"})
    with pytest.raises(DocumentError, match="already exists"):
        store.add_document("Transformer.pdf", [FRUIT])


def test_filename_is_sanitized(tmp_path):
    store = make_store(tmp_path)
    store.add_document("My Report (final).pdf", [FRUIT])
    assert store.documents() == ["my_report_final"]


def test_path_traversal_stays_inside_folder(tmp_path):
    store = make_store(tmp_path)
    store.add_document("../../evil.pdf", [FRUIT])
    assert (tmp_path / "uploads" / "evil.txt").exists()
    assert not (tmp_path / "evil.txt").exists()


def test_nameless_filename_gets_default(tmp_path):
    store = make_store(tmp_path)
    store.add_document("!!!.pdf", [FRUIT])
    assert store.documents() == ["document"]


def test_document_without_usable_text_is_rejected_and_not_saved(tmp_path):
    store = make_store(tmp_path)
    with pytest.raises(DocumentError, match="no usable text"):
        store.add_document("tiny.pdf", ["   ", "x"])
    assert store.documents() == []
    assert list((tmp_path / "uploads").glob("*.txt")) == []


def test_empty_store_returns_nothing(tmp_path):
    assert make_store(tmp_path).retrieve("engine") == []


def test_works_inside_hybrid_retriever(tmp_path):
    store = make_store(tmp_path)
    store.add_document("doc_a.pdf", [FRUIT])
    store.add_document("doc_b.pdf", [CARS])
    results = HybridRetriever([FakeWiki(), store]).retrieve("engine", k=5)
    sources = {r.source for r in results}
    assert "doc_b.txt" in sources
    assert "wiki.txt" in sources