import os

from rag_assistant.config import Settings
from rag_assistant.observability import enable_tracing


def clean_env(monkeypatch) -> None:
    # setenv first so monkeypatch restores the original state after the test
    for name in ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT"):
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)


def test_enabled_when_key_present(monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.setenv("LANGSMITH_API_KEY", "ls-key")
    settings = Settings(_env_file=None)
    monkeypatch.delenv("LANGSMITH_API_KEY")

    assert enable_tracing(settings) is True
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_API_KEY"] == "ls-key"
    assert os.environ["LANGSMITH_PROJECT"] == "rag-assistant"


def test_disabled_when_key_missing(monkeypatch):
    clean_env(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", "g")
    settings = Settings(_env_file=None)

    assert enable_tracing(settings) is False
    assert "LANGSMITH_TRACING" not in os.environ