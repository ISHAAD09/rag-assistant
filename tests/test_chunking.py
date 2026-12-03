from rag_assistant.ingestion.chunking import chunk_directory, chunk_text


def test_chunks_respect_size_limit():
    text = "Alpha beta gamma. " * 300
    chunks = chunk_text(text, "a.txt", chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(c.text) <= 200 for c in chunks)


def test_ids_are_unique_and_deterministic():
    text = "Alpha beta gamma. " * 300
    first = chunk_text(text, "a.txt", chunk_size=200, chunk_overlap=20)
    second = chunk_text(text, "a.txt", chunk_size=200, chunk_overlap=20)
    ids = [c.id for c in first]
    assert len(ids) == len(set(ids))
    assert ids == [c.id for c in second]


def test_empty_text_gives_no_chunks():
    assert chunk_text("   \n  ", "a.txt") == []


def test_directory_chunks_every_file_with_own_prefix(tmp_path):
    (tmp_path / "one.txt").write_text("First file. " * 200, encoding="utf-8")
    (tmp_path / "two.txt").write_text("Second file. " * 200, encoding="utf-8")
    chunks = chunk_directory(tmp_path, chunk_size=300, chunk_overlap=30)
    sources = {c.source for c in chunks}
    assert sources == {"one.txt", "two.txt"}
    assert all(c.id.startswith(c.source.removesuffix(".txt")) for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)

def test_tiny_fragments_are_dropped():
    text = "== See also ==\n\n" + "A proper sentence about retrieval systems. " * 20
    chunks = chunk_text(text, "a.txt", chunk_size=200, chunk_overlap=20, min_chars=30)
    assert all(len(c.text) >= 30 for c in chunks)