import sys
from pathlib import Path

from rag_assistant.ingestion.pdf import PdfError, extract_pages


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python scripts/pdf_smoke.py D:\\machine learning\\ML Exam Answers.pdf")
        return
    try:
        pages = extract_pages(Path(sys.argv[1]))
    except PdfError as exc:
        print("Error:", exc)
        return
    total = sum(len(p) for p in pages)
    print(f"Pages: {len(pages)} | characters: {total}")
    print("\nFirst 400 characters:\n", next(p for p in pages if p)[:400])


if __name__ == "__main__":
    main()