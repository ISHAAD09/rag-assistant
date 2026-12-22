import math

import pytest
from fpdf import FPDF

from rag_assistant.ingestion.service import UploadRejected, add_pdf_bytes
from rag_assistant.retrieval.uploads import UploadStore

VOCAB = ["apple", "banana", "car", "engine"]
TEXT = "Apple and banana make a fruit salad that many people enjoy every summer."


class FakeEmbedder:
    def _vec(self, text: str) -> list[float]:
        counts = [float(text.lower().split().count(w)) for w in VOCAB]
        norm = math.sqrt(sum(c * c for c in counts)) or 1.0
        return [c / norm for c in counts]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def make_store(tmp_path) -> UploadStore:
    return UploadStore(tmp_path / "uploads", tmp_path / "chroma", FakeEmbedder())


def pdf_bytes(pages: list[str]) -> bytes:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for text in pages:
        pdf.add_page()
        if text:
            pdf.multi_cell(0, 10, text)
    return bytes(pdf.output())


def test_valid_pdf_is_indexed(tmp_path):
    store = make_store(tmp_path)
    count = add_pdf_bytes(store, "fruit.pdf", pdf_bytes([TEXT]))
    assert count >= 1
    assert store.documents() == ["fruit"]


def test_non_pdf_extension_is_rejected(tmp_path):
    with pytest.raises(UploadRejected, match="Only PDF"):
        add_pdf_bytes(make_store(tmp_path), "notes.txt", b"hello")


def test_oversized_file_is_rejected(tmp_path):
    with pytest.raises(UploadRejected, match="too large"):
        add_pdf_bytes(make_store(tmp_path), "big.pdf", b"x" * 100, max_bytes=50)


def test_blank_pdf_is_rejected(tmp_path):
    with pytest.raises(UploadRejected, match="No extractable text"):
        add_pdf_bytes(make_store(tmp_path), "blank.pdf", pdf_bytes(["", ""]))


def test_garbage_bytes_are_rejected(tmp_path):
    with pytest.raises(UploadRejected):
        add_pdf_bytes(make_store(tmp_path), "fake.pdf", b"this is not a pdf")


def test_duplicate_name_is_rejected(tmp_path):
    store = make_store(tmp_path)
    add_pdf_bytes(store, "fruit.pdf", pdf_bytes([TEXT]))
    with pytest.raises(UploadRejected, match="already exists"):
        add_pdf_bytes(store, "fruit.pdf", pdf_bytes([TEXT]))