from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class PdfError(Exception):
    """Raised when a PDF cannot be turned into usable text."""


def extract_pages(path: Path) -> list[str]:
    """Return the text of each page. Raises PdfError if there is nothing usable."""
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise PdfError("The PDF is password-protected.")
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except PdfReadError as exc:
        raise PdfError(f"Could not read the file as a PDF: {exc}") from exc

    if not any(pages):
        raise PdfError("No extractable text found (scanned PDFs are not supported).")
    return pages