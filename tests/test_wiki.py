from rag_assistant.tools.wiki import wikipedia_lookup


class FakePage:
    def __init__(self, title: str, summary: str, exists: bool = True) -> None:
        self.title = title
        self.summary = summary
        self._exists = exists

    def exists(self) -> bool:
        return self._exists


class FakeClient:
    def __init__(self, page: FakePage) -> None:
        self._page = page

    def page(self, title: str) -> FakePage:
        return self._page


def test_returns_title_and_summary():
    client = FakeClient(FakePage("Python", "A programming language."))
    assert wikipedia_lookup("Python", client=client) == "Python: A programming language."


def test_long_summary_is_truncated():
    client = FakeClient(FakePage("Long", "word " * 1000))
    result = wikipedia_lookup("Long", client=client, max_chars=100)
    assert len(result) < 120
    assert result.endswith("...")


def test_missing_page_is_reported():
    client = FakeClient(FakePage("X", "", exists=False))
    assert "No Wikipedia page found" in wikipedia_lookup("X", client=client)