import os

from rag_assistant.config import Settings


def enable_tracing(settings: Settings) -> bool:
    """Turn on LangSmith tracing if a key is configured. Returns True if enabled."""
    if settings.langsmith_api_key is None:
        return False
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    return True