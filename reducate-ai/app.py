"""Streamlit interface for the local, PDF-grounded educational assistant."""

from pathlib import Path

import streamlit as st

from src.llm import LocalOllama, NOT_FOUND_ANSWER, OllamaError
from src.pdf_processor import PDFProcessingError, TextChunk, extract_pdf_chunks
from src.retriever import LocalRetriever, RetrievedChunk, RetrieverError


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PDF_PATH = PROJECT_ROOT / "data" / "syllabus.pdf"
SAMPLE_PDF_PATH = PROJECT_ROOT / "syllabus.pdf"
PDF_PATH = DATA_PDF_PATH if DATA_PDF_PATH.is_file() else SAMPLE_PDF_PATH
TOP_K = 4
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150


@st.cache_resource(show_spinner="Reading the PDF and building its local search index...")
def load_document(
    pdf_path: str, modified_time: float, chunk_size: int, overlap: int
) -> tuple[list[TextChunk], LocalRetriever]:
    """Cache the PDF chunks and embeddings until the file/settings change."""
    del modified_time  # Included in the cache key so replacing the PDF rebuilds it.
    chunks = extract_pdf_chunks(pdf_path, chunk_size, overlap)
    return chunks, LocalRetriever(chunks)


def main() -> None:
    st.set_page_config(page_title="Reducate.ai Study Assistant", page_icon="📘")
    st.title("Reducate.ai Study Assistant")
    st.caption(
        "Ask questions about a PDF. The document embeddings and answer model "
        "run locally on this device."
    )

    if not PDF_PATH.is_file():
        st.error(f"PDF not found: {PDF_PATH}")
        st.info(
            "Place your educational PDF at reducate-ai/data/syllabus.pdf, then "
            "reload this page. The PDF should contain selectable text."
        )
        st.stop()

    try:
        chunks, retriever = load_document(
            str(PDF_PATH),
            PDF_PATH.stat().st_mtime,
            CHUNK_SIZE,
            CHUNK_OVERLAP,
        )
    except (PDFProcessingError, RetrieverError, ValueError) as exc:
        st.error(str(exc))
        st.stop()

    st.sidebar.success(
        f"Indexed {len(chunks)} passages from {PDF_PATH.relative_to(PROJECT_ROOT)}"
    )
    st.sidebar.caption(f"Embedding model: all-MiniLM-L6-v2 (CPU)")
    st.sidebar.caption("Answer model: qwen2.5:1.5b (local Ollama)")

    with st.form("question_form"):
        question = st.text_input("Your question")
        submitted = st.form_submit_button("Ask")

    if submitted:
        if not question.strip():
            st.warning("Enter a question first.")
            return

        try:
            matches: list[RetrievedChunk] = retriever.search(question, top_k=TOP_K)
            ollama = LocalOllama()
            answer = ollama.answer(
                question,
                [(match.page_number, match.text) for match in matches],
            )
        except (RetrieverError, OllamaError, ValueError) as exc:
            st.error(str(exc))
            return

        st.subheader("Answer")
        st.write(answer)
        if answer != NOT_FOUND_ANSWER:
            pages = sorted({match.page_number for match in matches})
            st.caption("Retrieved source pages: " + ", ".join(map(str, pages)))

        st.subheader("Retrieved passages")
        for number, match in enumerate(matches, start=1):
            with st.expander(
                f"Passage {number} — PDF page {match.page_number} "
                f"(similarity {match.score:.3f})"
            ):
                st.write(match.text)


if __name__ == "__main__":
    main()
