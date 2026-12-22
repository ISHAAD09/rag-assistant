from langchain_core.tools import tool

from rag_assistant.retrieval.base import Retriever
from rag_assistant.tools.calculator import calculate
from rag_assistant.tools.stocks import get_stock_price
from rag_assistant.tools.web import web_search
from rag_assistant.tools.wiki import wikipedia_lookup

DOC_RESULTS = 4


def build_tools(retriever: Retriever) -> list:
    @tool("search_documents")
    def search_documents(query: str) -> str:
        """Search the knowledge base: articles on RAG, large language models, transformers and vector databases, plus any PDF documents the user has uploaded. Returns relevant passages with their source files."""
        chunks = retriever.retrieve(query, k=DOC_RESULTS)
        if not chunks:
            return "No relevant passages found."
        return "\n\n".join(
            f"[{i}] (source: {c.source})\n{c.text}" for i, c in enumerate(chunks, start=1)
        )

    @tool("wikipedia_lookup")
    def wikipedia_tool(topic: str) -> str:
        """Get the Wikipedia summary for a person, place, concept or event."""
        return wikipedia_lookup(topic)

    @tool("current_events_search")
    def web_search_tool(query: str) -> str:
        """Search the web for current events and recent information."""
        return web_search(query)

    @tool("get_stock_price")
    def stock_tool(ticker: str) -> str:
        """Get the latest stock price for a ticker symbol such as AAPL or MSFT."""
        return get_stock_price(ticker)

    @tool("calculate")
    def calculator_tool(expression: str) -> str:
        """Evaluate a math expression such as '(2+3)*4', '15/100*2480' or 'sqrt(144)'."""
        return calculate(expression)

    return [
        search_documents,
        wikipedia_tool,
        web_search_tool,
        stock_tool,
        calculator_tool,
    ]