from pathlib import Path

import wikipediaapi

TOPICS = [
    "Retrieval-augmented generation",
    "Large language model",
    "Vector database",
    "Transformer (deep learning architecture)",
]

OUT_DIR = Path("data/raw")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wiki = wikipediaapi.Wikipedia(
        user_agent="rag-assistant-learning-project (personal use)",
        language="en",
    )
    for title in TOPICS:
        page = wiki.page(title)
        if not page.exists():
            print(f"MISSING: {title}")
            continue
        filename = title.split(" (")[0].lower().replace(" ", "_") + ".txt"
        (OUT_DIR / filename).write_text(page.text, encoding="utf-8")
        print(f"Saved {filename}: {len(page.text)} characters")


if __name__ == "__main__":
    main()