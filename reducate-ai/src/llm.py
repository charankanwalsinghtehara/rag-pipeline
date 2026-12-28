"""Send grounded questions to a local Ollama server."""

from urllib.parse import urlparse
import os

import requests


DEFAULT_MODEL = "qwen2.5:1.5b"
DEFAULT_BASE_URL = "http://localhost:11434"
NOT_FOUND_ANSWER = (
    "I could not find an answer to that question in the provided document."
)


class OllamaError(Exception):
    """Raised when the local Ollama server or requested model is unavailable."""


class LocalOllama:
    """Small client for Ollama's local chat API; remote hosts are rejected."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        timeout_seconds: int = 180,
    ) -> None:
        self.model = model or os.getenv("OLLAMA_MODEL", DEFAULT_MODEL)
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
        self.timeout_seconds = timeout_seconds

        parsed_url = urlparse(self.base_url)
        if (
            parsed_url.scheme != "http"
            or parsed_url.hostname not in {"localhost", "127.0.0.1", "::1"}
        ):
            raise OllamaError(
                "Ollama must use a loopback URL (localhost or 127.0.0.1) "
                "so inference stays on this device."
            )

    def _check_model(self) -> None:
        try:
            response = requests.get(
                f"{self.base_url}/api/tags", timeout=5
            )
            response.raise_for_status()
            available = {
                item.get("name") or item.get("model")
                for item in response.json().get("models", [])
            }
        except requests.RequestException as exc:
            raise OllamaError(
                "Could not reach the local Ollama server at "
                f"{self.base_url}. Start Ollama and try again."
            ) from exc
        except (ValueError, AttributeError) as exc:
            raise OllamaError("Ollama returned an invalid model list.") from exc

        if self.model not in available:
            raise OllamaError(
                f"Model '{self.model}' is not installed in Ollama. "
                f"Run: ollama pull {self.model}"
            )

    def answer(self, question: str, passages: list[tuple[int, str]]) -> str:
        """Answer only from retrieved passages, or return an honest refusal."""
        if not question.strip():
            raise ValueError("Question cannot be empty.")
        if not passages:
            return NOT_FOUND_ANSWER

        self._check_model()
        formatted_passages = "\n\n".join(
            f"[PDF page {page_number}]\n{text}"
            for page_number, text in passages
        )
        prompt = (
            "Answer the question using only the document passages below. "
            "Do not use outside knowledge or guess. If the passages do not "
            "clearly contain the answer, respond with exactly NOT_FOUND. "
            "Do not make up page numbers or citations.\n\n"
            f"DOCUMENT PASSAGES:\n{formatted_passages}\n\n"
            f"QUESTION:\n{question}"
        )

        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "options": {"temperature": 0.1},
                },
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            answer = response.json()["message"]["content"].strip()
        except requests.RequestException as exc:
            raise OllamaError(f"Ollama could not generate an answer: {exc}") from exc
        except (ValueError, KeyError, TypeError) as exc:
            raise OllamaError("Ollama returned an invalid answer response.") from exc

        if answer.upper().strip("`* .") == "NOT_FOUND":
            return NOT_FOUND_ANSWER
        return answer
