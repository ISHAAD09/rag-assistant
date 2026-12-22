import sys
from pathlib import Path

from rag_assistant.config import get_settings
from rag_assistant.ingestion.pdf import PdfError, extract_pages
from rag_assistant.retrieval.factory import (
    build_embedder,
    build_retriever,
    build_upload_store,
)
from rag_assistant.retrieval.uploads import DocumentError


def main() -> None:
    if len(sys.argv) != 3:
        print('Usage: python scripts/upload_smoke.py path/to/file.pdf "your question"')
        return
    pdf_path, question = Path(sys.argv[1]), sys.argv[2]

    settings = get_settings()
    embedder = build_embedder(settings)
    store = build_upload_store(settings, embedder)

    try:
        count = store.add_document(pdf_path.name, extract_pages(pdf_path))
        print(f"Indexed {count} chunks from {pdf_path.name}")
    except (PdfError, DocumentError) as exc:
        print("Note:", exc)
    print("Uploaded documents:", store.documents())

    retriever = build_retriever(settings, embedder=embedder, uploads=store)
    print(f"\nQuestion: {question}")
    for r in retriever.retrieve(question, k=3):
        print(f"  [{r.score:.2f}] {r.source}: {r.text[:120]!r}")


if __name__ == "__main__":
    main()