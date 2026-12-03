import math
import re

_TICKER = re.compile(r"^[A-Z0-9.\-^=]{1,12}$")


def _yfinance_price(ticker: str) -> tuple[float | None, str]:
    import yfinance as yf

    info = yf.Ticker(ticker).fast_info
    price = info["last_price"]
    currency = info["currency"]
    if price is None or math.isnan(price):
        return None, currency
    return float(price), currency


def get_stock_price(ticker: str, fetcher=None) -> str:
    """Return the latest price for a stock ticker such as 'AAPL'."""
    symbol = ticker.strip().upper()
    if not _TICKER.match(symbol):
        return f"Error: '{ticker}' is not a valid ticker symbol."
    fetcher = fetcher or _yfinance_price
    try:
        price, currency = fetcher(symbol)
    except Exception as exc:
        return f"Error fetching price for {symbol}: {exc}"
    if price is None:
        return f"No price data found for {symbol}."
    return f"{symbol}: {price:.2f} {currency}"