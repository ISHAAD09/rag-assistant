from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class RetrievedChunk:
    id: str
    text: str
    source: str
    score: float


class Retriever(Protocol):
    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]: ...