import pytest
from fpdf import FPDF

from rag_assistant.ingestion.pdf import PdfError, extract_pages


def make_pdf(path, pages: list[str]) -> None:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for text in pages:
        pdf.add_page()
        if text:
            pdf.multi_cell(0, 10, text)
    pdf.output(str(path))


def test_extracts_text_per_page(tmp_path):
    path = tmp_path / "doc.pdf"
    make_pdf(path, ["Hello page one", "Second page text"])
    pages = extract_pages(path)
    assert len(pages) == 2
    assert "Hello page one" in pages[0]
    assert "Second page text" in pages[1]


def test_blank_pages_are_kept_in_position(tmp_path):
    path = tmp_path / "doc.pdf"
    make_pdf(path, ["First page text", "", "Third page text"])
    pages = extract_pages(path)
    assert len(pages) == 3
    assert pages[1] == ""


def test_pdf_without_text_is_rejected(tmp_path):
    path = tmp_path / "blank.pdf"
    make_pdf(path, ["", ""])
    with pytest.raises(PdfError, match="No extractable text"):
        extract_pages(path)


def test_non_pdf_file_is_rejected(tmp_path):
    path = tmp_path / "fake.pdf"
    path.write_text("this is not a pdf", encoding="utf-8")
    with pytest.raises(PdfError):
        extract_pages(path)


def test_empty_file_is_rejected(tmp_path):
    path = tmp_path / "empty.pdf"
    path.write_bytes(b"")
    with pytest.raises(PdfError):
        extract_pages(path)