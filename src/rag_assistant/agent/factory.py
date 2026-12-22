from dataclasses import dataclass
from typing import Any

from langchain_groq import ChatGroq

from rag_assistant.agent.graph import build_graph
from rag_assistant.agent.tools import build_tools
from rag_assistant.config import Settings
from rag_assistant.memory.sqlite import create_checkpointer
from rag_assistant.retrieval.factory import (
    build_embedder,
    build_retriever,
    build_upload_store,
)
from rag_assistant.retrieval.uploads import UploadStore


@dataclass(frozen=True)
class App:
    graph: Any
    uploads: UploadStore


def build_app(settings: Settings) -> App:
    embedder = build_embedder(settings)
    uploads = build_upload_store(settings, embedder)
    retriever = build_retriever(settings, embedder=embedder, uploads=uploads)
    llm = ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key.get_secret_value(),
        temperature=0,
    )
    checkpointer = create_checkpointer(settings.sqlite_path)
    graph = build_graph(llm, build_tools(retriever), checkpointer=checkpointer)
    return App(graph=graph, uploads=uploads)


def build_agent(settings: Settings):
    return build_app(settings).graph