from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    groq_api_key: SecretStr
    tavily_api_key: SecretStr | None = None
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "rag-assistant"
    groq_model: str = "openai/gpt-oss-120b"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    chroma_dir: Path = Path("data/chroma")
    sqlite_path: Path = Path("data/memory.sqlite")
    raw_dir: Path = Path("data/raw")
    uploads_dir: Path = Path("data/uploads")


@lru_cache
def get_settings() -> Settings:
    return Settings()