# Reducate.ai — Part A: Local PDF Study Assistant

A small retrieval-augmented generation (RAG) study assistant. It reads a PDF,
embeds its passages on the CPU, retrieves relevant passages, and asks a local
Ollama model to answer from that evidence. The PDF and questions stay on the
device; the application does not call a hosted LLM API.

## Architecture

1. `src/pdf_processor.py` extracts text one page at a time with PyMuPDF and
   splits it into overlapping chunks while keeping one-based PDF page numbers.
2. `src/retriever.py` embeds the chunks with
   `sentence-transformers/all-MiniLM-L6-v2` on CPU and ranks them with NumPy
   cosine similarity.
3. `src/llm.py` sends the question and retrieved evidence to Ollama's local
   HTTP API. It refuses non-loopback Ollama URLs and instructs the model to
   return `NOT_FOUND` when the evidence is insufficient.
4. `app.py` provides the Streamlit interface and shows both retrieved
   passages and the pages from which they came.

## Requirements

- Python 3.10 or newer
- Ollama running locally
- `qwen2.5:1.5b` installed in Ollama (about 1 GB; exact size varies)
- Internet access for the first Python package and sentence-transformer model
  downloads; inference itself is local

## Install and run

From the `reducate-ai` directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install CPU-only PyTorch first (the project uses a CPU-only embedding model).
Then install the remaining packages:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Get the local answer model and start Ollama:

```bash
ollama pull qwen2.5:1.5b
```

Ensure Ollama is running (run `ollama serve` in a terminal only if it is not
already running). In another terminal, activate the same virtual environment,
place your selectable-text PDF at `data/syllabus.pdf`, and launch the interface.
If that file is absent, the app uses the included root-level `syllabus.pdf`
sample instead:

```bash
source .venv/bin/activate
streamlit run app.py
```

On first launch, the embedding model is downloaded and cached locally. For
another locally installed Ollama model, set `OLLAMA_MODEL` before starting
Streamlit. The default is the assignment's `qwen2.5:1.5b`.

## Sample PDF used during initial development

The root-level fallback `syllabus.pdf` is Allen B. Downey's
*Think Python, 2nd edition*, downloaded from
[Green Tea Press](https://greenteapress.com/thinkpython2/thinkpython2.pdf).
It is a public educational book under the
[Creative Commons Attribution-NonCommercial 3.0 license](https://creativecommons.org/licenses/by-nc/3.0/).
Keep its attribution/license in mind if redistributing the PDF. Put your
assignment document at `data/syllabus.pdf`; the app prefers that path when
present.

## Example questions

- Which council prepared this model curriculum?
- What are the programme outcomes described in the curriculum?
- What is the capital city of Mars? (This is not in the document and should
  receive a not-found response.)

## Current limitations

- PDFs need selectable text; scanned pages require OCR, which is not included.
- The answer model may still make mistakes. Review the displayed passages
  before relying on an answer.
- Page references are the physical PDF page numbers, not printed book page
  labels.
- Embeddings and generation are local, but the first-time package/model
  downloads require internet access.
