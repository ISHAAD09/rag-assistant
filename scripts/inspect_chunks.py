from pathlib import Path

from rag_assistant.evaluation.dataset import load_dataset
from rag_assistant.ingestion.chunking import chunk_directory

RAW_DIR = Path("data/raw")
GOLDEN = Path("eval_data/golden.json")


def norm(text: str) -> str:
    return " ".join(text.split())


def main() -> None:
    chunks = chunk_directory(RAW_DIR)
    lengths = [len(c.text) for c in chunks]
    print(f"Total chunks : {len(chunks)}")
    print(f"Avg length   : {sum(lengths) // len(lengths)} chars")
    print(f"Min / Max    : {min(lengths)} / {max(lengths)}")
    for source in sorted({c.source for c in chunks}):
        count = sum(1 for c in chunks if c.source == source)
        print(f"  {source}: {count} chunks")

    items = load_dataset(GOLDEN)
    by_source: dict[str, list[str]] = {}
    for c in chunks:
        by_source.setdefault(c.source, []).append(norm(c.text))

    intact = 0
    split_items = []
    for item in items:
        evidence = norm(item.evidence)
        if any(evidence in text for text in by_source[item.source_file]):
            intact += 1
        else:
            split_items.append(item.question)

    print(f"\nEvidence intact in one chunk: {intact}/{len(items)}")
    for q in split_items:
        print("  SPLIT:", q)

    print("\nSample chunk:\n", chunks[5].text)


if __name__ == "__main__":
    main()