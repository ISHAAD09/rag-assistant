from rag_assistant.evaluation.dataset import (
    GoldenItem,
    load_dataset,
    save_dataset,
    validate_against_corpus,
)


def make_item(**overrides) -> GoldenItem:
    base = dict(
        question="What is X?",
        ground_truth="X is Y.",
        source_file="a.txt",
        evidence="X is  Y.",
    )
    base.update(overrides)
    return GoldenItem(**base)


def test_valid_item_passes(tmp_path):
    (tmp_path / "a.txt").write_text("Intro. X is Y.\nMore text.", encoding="utf-8")
    assert validate_against_corpus([make_item()], tmp_path) == []


def test_missing_evidence_is_reported(tmp_path):
    (tmp_path / "a.txt").write_text("Nothing relevant here.", encoding="utf-8")
    errors = validate_against_corpus([make_item()], tmp_path)
    assert len(errors) == 1


def test_missing_file_is_reported(tmp_path):
    errors = validate_against_corpus([make_item()], tmp_path)
    assert "not found" in errors[0]


def test_save_and_load_roundtrip(tmp_path):
    path = tmp_path / "out" / "golden.json"
    save_dataset([make_item()], path)
    assert load_dataset(path) == [make_item()]