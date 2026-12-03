from rag_assistant.tools.stocks import get_stock_price


def test_formats_price():
    assert get_stock_price("AAPL", fetcher=lambda t: (189.456, "USD")) == "AAPL: 189.46 USD"


def test_ticker_is_normalized():
    seen = []

    def fetcher(ticker):
        seen.append(ticker)
        return 10.0, "USD"

    get_stock_price("  msft ", fetcher=fetcher)
    assert seen == ["MSFT"]


def test_invalid_ticker_is_rejected():
    assert get_stock_price("DROP TABLE;", fetcher=lambda t: (1.0, "USD")).startswith("Error")


def test_fetch_error_is_returned_as_text():
    def boom(ticker):
        raise RuntimeError("network down")

    assert "network down" in get_stock_price("AAPL", fetcher=boom)


def test_missing_price_is_reported():
    assert "No price data" in get_stock_price("AAPL", fetcher=lambda t: (None, "USD"))