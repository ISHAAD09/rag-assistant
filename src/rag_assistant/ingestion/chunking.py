from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass(frozen=True)
class Chunk:
    id: str      # e.g. "transformer-0007", stable across runs
    text: str
    source: str  # file name, e.g. "transformer.txt"
    index: int   # position within the source file


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    min_chars: int = 30,
) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    pieces = [p.strip() for p in splitter.split_text(text)]
    pieces = [p for p in pieces if len(p) >= min_chars]
    stem = Path(source).stem
    return [
        Chunk(id=f"{stem}-{i:04d}", text=p, source=source, index=i)
        for i, p in enumerate(pieces)
    ]


def chunk_directory(
    raw_dir: Path,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(raw_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        chunks.extend(chunk_text(text, path.name, chunk_size, chunk_overlap))
    return chunks