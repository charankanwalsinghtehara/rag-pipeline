"""Create local sentence-transformer embeddings and retrieve relevant chunks."""

from dataclasses import dataclass

import numpy as np
import requests

from src.pdf_processor import TextChunk


EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class RetrieverError(Exception):
    """Raised when the local embedding model cannot be loaded or used."""


@dataclass(frozen=True)
class RetrievedChunk:
    """A document chunk and its cosine similarity to the user's question."""

    text: str
    page_number: int
    score: float


class LocalRetriever:
    """Embed document chunks locally and search them with cosine similarity."""

    def __init__(
        self,
        chunks: list[TextChunk],
        model_name: str = EMBEDDING_MODEL_NAME,
    ) -> None:
        if not chunks:
            raise ValueError("At least one text chunk is required.")

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RetrieverError(
                "sentence-transformers is missing. Install project dependencies "
                "with 'python -m pip install -r requirements.txt'."
            ) from exc

        try:
            self.model = SentenceTransformer(model_name, device="cpu")
            self.chunks = chunks
            self.embeddings = self.model.encode(
                [chunk.text for chunk in chunks],
                batch_size=16,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            ).astype(np.float32, copy=False)
        except (OSError, ValueError, RuntimeError, requests.RequestException) as exc:
            raise RetrieverError(
                f"Could not load or run embedding model '{model_name}': {exc}"
            ) from exc

    def search(self, question: str, top_k: int = 4) -> list[RetrievedChunk]:
        """Return the top matching chunks with cosine similarity scores."""
        if not question.strip():
            raise ValueError("Question cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        try:
            question_embedding = self.model.encode(
                question,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            ).astype(np.float32, copy=False)
        except (OSError, ValueError, RuntimeError) as exc:
            raise RetrieverError(f"Could not embed the question: {exc}") from exc

        similarities = self.embeddings @ question_embedding
        best_indexes = np.argsort(similarities)[::-1][:top_k]
        return [
            RetrievedChunk(
                text=self.chunks[index].text,
                page_number=self.chunks[index].page_number,
                score=float(similarities[index]),
            )
            for index in best_indexes
        ]
