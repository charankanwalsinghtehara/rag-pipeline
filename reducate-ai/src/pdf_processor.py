"""Extract PDF text and split it into page-aware overlapping chunks."""

from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class TextChunk:
    """A piece of extracted text and its one-based PDF page number."""

    text: str
    page_number: int


class PDFProcessingError(Exception):
    """Raised when a PDF cannot be read or contains no extractable text."""


def split_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    """Split text into approximately chunk_size-character pieces with overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between zero and chunk_size - 1.")

    cleaned_text = re.sub(r"\s+", " ", text).strip()
    if not cleaned_text:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(cleaned_text):
        end = min(start + chunk_size, len(cleaned_text))
        if end < len(cleaned_text):
            # Avoid chopping a word when a nearby space gives a clean boundary.
            boundary = cleaned_text.rfind(" ", start, end)
            if boundary > start + int(chunk_size * 0.6):
                end = boundary

        piece = cleaned_text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end == len(cleaned_text):
            break
        start = max(start + 1, end - overlap)

    return chunks


def extract_pdf_chunks(
    pdf_path: str | Path,
    chunk_size: int = 900,
    overlap: int = 150,
) -> list[TextChunk]:
    """Read each PDF page and return chunks tagged with the physical page."""
    path = Path(pdf_path)
    if not path.is_file():
        raise PDFProcessingError(f"PDF file not found: {path}")

    try:
        import pymupdf
    except ImportError as exc:
        raise PDFProcessingError(
            "PyMuPDF is missing. Install project dependencies with "
            "'python -m pip install -r requirements.txt'."
        ) from exc

    try:
        chunks: list[TextChunk] = []
        with pymupdf.open(path) as document:
            for page_index, page in enumerate(document):
                page_text = page.get_text("text")
                for piece in split_text(page_text, chunk_size, overlap):
                    chunks.append(TextChunk(text=piece, page_number=page_index + 1))
    except (RuntimeError, ValueError, OSError) as exc:
        raise PDFProcessingError(f"Could not read PDF '{path}': {exc}") from exc

    if not chunks:
        raise PDFProcessingError(
            "No selectable text was found in the PDF. Scanned PDFs need OCR "
            "before they can be used."
        )
    return chunks
