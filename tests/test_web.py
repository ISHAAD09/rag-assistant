from rag_assistant.tools.web import web_search


class FakeClient:
    def __init__(self, response=None, error=None) -> None:
        self._response = response
        self._error = error

    def search(self, query: str, max_results: int = 3):
        if self._error:
            raise self._error
        return self._response


def test_formats_results():
    client = FakeClient({"results": [{"title": "T", "url": "http://x.com", "content": "body"}]})
    result = web_search("q", client=client)
    assert "[1] T (http://x.com)" in result
    assert "body" in result


def test_no_results_message():
    assert web_search("q", client=FakeClient({"results": []})) == "No web results found."


def test_client_error_is_returned_as_text():
    client = FakeClient(error=RuntimeError("rate limited"))
    assert "rate limited" in web_search("q", client=client)