from rag_assistant.retrieval.base import RetrievedChunk
from rag_assistant.retrieval.fusion import reciprocal_rank_fusion


def rc(id_: str) -> RetrievedChunk:
    return RetrievedChunk(id=id_, text=id_, source="a.txt", score=0.0)


def test_chunk_in_both_lists_wins():
    fused = reciprocal_rank_fusion([[rc("a"), rc("b")], [rc("c"), rc("b")]])
    assert fused[0].id == "b"


def test_no_duplicate_ids():
    fused = reciprocal_rank_fusion([[rc("a"), rc("b")], [rc("b"), rc("a")]])
    ids = [c.id for c in fused]
    assert len(ids) == len(set(ids)) == 2


def test_empty_input_returns_empty():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []