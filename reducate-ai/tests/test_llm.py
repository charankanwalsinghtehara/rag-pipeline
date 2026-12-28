"""Focused tests for local-only Ollama safety and error messages."""

import pytest
import requests

from src.llm import LocalOllama, OllamaError, NOT_FOUND_ANSWER


def test_remote_ollama_host_is_rejected() -> None:
    with pytest.raises(OllamaError, match="loopback"):
        LocalOllama(base_url="http://example.com:11434")


def test_empty_evidence_returns_not_found_without_server_call() -> None:
    answer = LocalOllama(model="not-installed").answer(
        "What is the answer?", []
    )

    assert answer == NOT_FOUND_ANSWER


def test_missing_model_error_includes_pull_command(monkeypatch) -> None:
    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"models": [{"name": "qwen2.5:3b"}]}

    monkeypatch.setattr("src.llm.requests.get", lambda *args, **kwargs: FakeResponse())
    client = LocalOllama(model="qwen2.5:1.5b")

    with pytest.raises(OllamaError, match=r"ollama pull qwen2.5:1\.5b"):
        client._check_model()


def test_unavailable_ollama_server_has_a_clear_error(monkeypatch) -> None:
    def fail_request(*args, **kwargs):
        raise requests.ConnectionError("connection refused")

    monkeypatch.setattr("src.llm.requests.get", fail_request)
    client = LocalOllama()

    with pytest.raises(OllamaError, match="Start Ollama"):
        client.answer("What is a variable?", [(1, "A variable is a name.")])
