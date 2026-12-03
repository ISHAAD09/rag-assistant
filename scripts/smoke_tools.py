from rag_assistant.tools.calculator import calculate
from rag_assistant.tools.stocks import get_stock_price
from rag_assistant.tools.web import web_search
from rag_assistant.tools.wiki import wikipedia_lookup


def main() -> None:
    print("CALC  :", calculate("sqrt(144) + 2**10"))
    print("WIKI  :", wikipedia_lookup("Vector database")[:200])
    print("STOCK :", get_stock_price("AAPL"))
    print("WEB   :", web_search("LangGraph latest release")[:400])


if __name__ == "__main__":
    main()