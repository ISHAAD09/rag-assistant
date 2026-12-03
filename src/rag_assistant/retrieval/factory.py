from rag_assistant.config import Settings
from rag_assistant.ingestion.chunking import chunk_directory
from rag_assistant.retrieval.base import Retriever
from rag_assistant.retrieval.dense import DenseRetriever
from rag_assistant.retrieval.embeddings import SentenceTransformerEmbedder
from rag_assistant.retrieval.hybrid import HybridRetriever
from rag_assistant.retrieval.reranker import CrossEncoderScorer, RerankingRetriever
from rag_assistant.retrieval.sparse import BM25Retriever


def build_retriever(settings: Settings, candidates: int = 20) -> Retriever:
    chunks = chunk_directory(settings.raw_dir)
    dense = DenseRetriever(
        settings.chroma_dir, SentenceTransformerEmbedder(settings.embedding_model)
    )
    sparse = BM25Retriever(chunks)
    hybrid = HybridRetriever([dense, sparse], candidates=candidates)
    scorer = CrossEncoderScorer(settings.reranker_model)
    return RerankingRetriever(hybrid, scorer, candidates=candidates)