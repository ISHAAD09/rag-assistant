from rag_assistant.config import Settings
from rag_assistant.ingestion.chunking import chunk_directory
from rag_assistant.retrieval.base import Retriever
from rag_assistant.retrieval.dense import DenseRetriever
from rag_assistant.retrieval.embeddings import Embedder, SentenceTransformerEmbedder
from rag_assistant.retrieval.hybrid import HybridRetriever
from rag_assistant.retrieval.reranker import CrossEncoderScorer, RerankingRetriever
from rag_assistant.retrieval.sparse import BM25Retriever
from rag_assistant.retrieval.uploads import UploadStore


def build_embedder(settings: Settings) -> Embedder:
    return SentenceTransformerEmbedder(settings.embedding_model)


def build_upload_store(settings: Settings, embedder: Embedder) -> UploadStore:
    reserved = {p.stem for p in settings.raw_dir.glob("*.txt")}
    return UploadStore(
        settings.uploads_dir, settings.chroma_dir, embedder, reserved_names=reserved
    )


def build_retriever(
    settings: Settings,
    candidates: int = 20,
    embedder: Embedder | None = None,
    uploads: UploadStore | None = None,
) -> Retriever:
    embedder = embedder or build_embedder(settings)
    chunks = chunk_directory(settings.raw_dir)
    retrievers: list[Retriever] = [
        DenseRetriever(settings.chroma_dir, embedder),
        BM25Retriever(chunks),
    ]
    if uploads is not None:
        retrievers.append(uploads)
    hybrid = HybridRetriever(retrievers, candidates=candidates)
    scorer = CrossEncoderScorer(settings.reranker_model)
    return RerankingRetriever(hybrid, scorer, candidates=candidates)