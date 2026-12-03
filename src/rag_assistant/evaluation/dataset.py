import json
from pathlib import Path

from pydantic import BaseModel


class GoldenItem(BaseModel):
    question: str
    ground_truth: str
    source_file: str
    evidence: str  # sentence copied verbatim from the source file


def _norm(text: str) -> str:
    return " ".join(text.split())


def validate_against_corpus(items: list[GoldenItem], raw_dir: Path) -> list[str]:
    """Return a list of error messages. Empty list means all items are valid."""
    errors: list[str] = []
    cache: dict[str, str] = {}
    for i, item in enumerate(items):
        path = raw_dir / item.source_file
        if not path.exists():
            errors.append(f"[{i}] source file not found: {item.source_file}")
            continue
        if item.source_file not in cache:
            cache[item.source_file] = _norm(path.read_text(encoding="utf-8"))
        if _norm(item.evidence) not in cache[item.source_file]:
            errors.append(f"[{i}] evidence not found in {item.source_file}")
    return errors


def save_dataset(items: list[GoldenItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [item.model_dump() for item in items]
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def load_dataset(path: Path) -> list[GoldenItem]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [GoldenItem(**d) for d in data]