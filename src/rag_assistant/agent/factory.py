from langchain_groq import ChatGroq

from rag_assistant.agent.graph import build_graph
from rag_assistant.agent.tools import build_tools
from rag_assistant.config import Settings
from rag_assistant.memory.sqlite import create_checkpointer
from rag_assistant.retrieval.factory import build_retriever


def build_agent(settings: Settings):
    llm = ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key.get_secret_value(),
        temperature=0,
    )
    checkpointer = create_checkpointer(settings.sqlite_path)
    return build_graph(
        llm, build_tools(build_retriever(settings)), checkpointer=checkpointer
    )