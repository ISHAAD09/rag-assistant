import tempfile
from pathlib import Path

from rag_assistant.ingestion.pdf import PdfError, extract_pages
from rag_assistant.retrieval.uploads import DocumentError, UploadStore

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


class UploadRejected(Exception):
    """Raised with a user-readable message when an upload cannot be accepted."""


def add_pdf_bytes(
    store: UploadStore,
    filename: str,
    data: bytes,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> int:
    """Validate and index an uploaded PDF. Returns the number of chunks added."""
    if not filename.lower().endswith(".pdf"):
        raise UploadRejected("Only PDF files are supported.")
    if len(data) > max_bytes:
        raise UploadRejected(f"File is too large (limit {max_bytes // (1024 * 1024)} MB).")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "upload.pdf"
        path.write_bytes(data)
        try:
            pages = extract_pages(path)
        except PdfError as exc:
            raise UploadRejected(str(exc)) from exc

    try:
        return store.add_document(filename, pages)
    except DocumentError as exc:
        raise UploadRejected(str(exc)) from exc