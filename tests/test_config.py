import pytest
from pydantic import ValidationError

from rag_assistant.config import Settings


def test_loads_key_and_defaults(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    s = Settings(_env_file=None)
    assert s.groq_api_key.get_secret_value() == "test-key"
    assert s.groq_model == "openai/gpt-oss-120b"


def test_missing_key_fails_fast(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_secret_not_leaked_in_repr(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "super-secret")
    assert "super-secret" not in repr(Settings(_env_file=None))