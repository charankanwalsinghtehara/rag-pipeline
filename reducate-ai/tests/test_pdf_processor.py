"""Focused tests for page-aware PDF chunking."""

import pytest

from src.pdf_processor import PDFProcessingError, extract_pdf_chunks, split_text


def test_split_text_keeps_overlapping_content() -> None:
    text = "one two three four five six seven eight nine ten"

    chunks = split_text(text, chunk_size=20, overlap=5)

    assert len(chunks) > 1
    assert all(chunk for chunk in chunks)
    assert "five" in " ".join(chunks)


def test_split_text_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError, match="overlap"):
        split_text("some text", chunk_size=10, overlap=10)


def test_extract_pdf_chunks_preserves_one_based_page_numbers(tmp_path) -> None:
    pymupdf = pytest.importorskip("pymupdf")
    pdf_path = tmp_path / "two-pages.pdf"
    document = pymupdf.open()
    for page_text in ("first page has a unique phrase", "second page has another phrase"):
        page = document.new_page()
        page.insert_text((72, 72), page_text)
    document.save(pdf_path)
    document.close()

    chunks = extract_pdf_chunks(pdf_path, chunk_size=100, overlap=10)

    assert [(chunk.page_number, chunk.text) for chunk in chunks] == [
        (1, "first page has a unique phrase"),
        (2, "second page has another phrase"),
    ]


def test_missing_pdf_has_a_clear_error(tmp_path) -> None:
    with pytest.raises(PDFProcessingError, match="not found"):
        extract_pdf_chunks(tmp_path / "missing.pdf")
