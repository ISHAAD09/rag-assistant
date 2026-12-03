import json
import time
from pathlib import Path

from groq import Groq

from rag_assistant.config import get_settings
from rag_assistant.evaluation.dataset import (
    GoldenItem,
    save_dataset,
    validate_against_corpus,
)

RAW_DIR = Path("data/raw")
OUT_PATH = Path("eval_data/golden.json")
WINDOW = 5000          # characters sent to the model per call
MAX_WINDOWS = 3        # windows per article
QUESTIONS_PER_WINDOW = 3

PROMPT = """You write test questions for a retrieval system.
Read the passage below and write exactly {n} question-answer pairs.

Rules:
- Each question must be self-contained (never say "the passage" or "the text").
- Each question must be answerable only from this passage.
- ground_truth is a short answer of 1-2 sentences.
- evidence is ONE sentence copied word-for-word from the passage that supports the answer.

Return ONLY valid JSON in this shape:
{{"items": [{{"question": "...", "ground_truth": "...", "evidence": "..."}}]}}

PASSAGE:
{passage}
"""


def windows(text: str) -> list[str]:
    if len(text) <= WINDOW:
        return [text]
    n = min(MAX_WINDOWS, max(2, len(text) // WINDOW))
    step = (len(text) - WINDOW) / (n - 1)
    return [text[int(i * step): int(i * step) + WINDOW] for i in range(n)]


def ask(client: Groq, model: str, passage: str) -> list[dict]:
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": PROMPT.format(n=QUESTIONS_PER_WINDOW, passage=passage),
                    }
                ],
                response_format={"type": "json_object"},
                max_tokens=3000,
            )
            return json.loads(response.choices[0].message.content)["items"]
        except Exception as exc:  # network, rate limit, bad JSON
            print(f"  retry {attempt + 1}/3 after error: {exc}")
            time.sleep(20)
    return []


def main() -> None:
    settings = get_settings()
    client = Groq(api_key=settings.groq_api_key.get_secret_value())

    items: list[GoldenItem] = []
    for path in sorted(RAW_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        for passage in windows(text):
            print(f"{path.name}: generating...")
            for raw in ask(client, settings.groq_model, passage):
                items.append(GoldenItem(source_file=path.name, **raw))
            time.sleep(3)

    errors = validate_against_corpus(items, RAW_DIR)
    bad = {int(e.split("]")[0][1:]) for e in errors}
    good = [item for i, item in enumerate(items) if i not in bad]

    save_dataset(good, OUT_PATH)
    print(f"\nGenerated: {len(items)} | Verified and kept: {len(good)} | Dropped: {len(bad)}")
    print(f"Saved to {OUT_PATH}")


if __name__ == "__main__":
    main()