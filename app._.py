"""
PDF RAG – Grounded Question Answering
-------------------------------------
Standalone local application using:
- Ollama: nomic-embed-text and llama3.2:1b
- ChromaDB: persistent vector storage
- Gradio: web interface
- pypdf: PDF text extraction

Prerequisites:
1. Install and start Ollama.
2. Run:
      ollama pull nomic-embed-text
      ollama pull llama3.2:1b
3. Install Python dependencies:
      pip install -r requirements.txt
4. Start the app:
      python app.py

Environment variables (optional):
    OLLAMA_BASE_URL=http://localhost:11434
    OLLAMA_EMBED_MODEL=nomic-embed-text
    OLLAMA_CHAT_MODEL=llama3.2:1b
    CHROMA_PATH=./chroma_db
"""

import os
import uuid
from pathlib import Path
from typing import List, Dict, Tuple

import chromadb
import gradio as gr
import requests
from pypdf import PdfReader


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2:1b")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 3

# This app keeps one active PDF collection at a time.
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = None
active_pdf_name = None


# ---------------------------------------------------------------------
# Ollama helpers
# ---------------------------------------------------------------------

def check_ollama_connection() -> None:
    """Raise a helpful error if the local Ollama server is unavailable."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            "Cannot connect to Ollama. Make sure Ollama is installed and running. "
            f"Expected server: {OLLAMA_BASE_URL}"
        ) from exc


def check_model_available(model_name: str) -> None:
    """Check whether a model is already downloaded in Ollama."""
    response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=10)
    response.raise_for_status()
    model_names = {
        item.get("name", "")
        for item in response.json().get("models", [])
    }
    # Ollama may report a tag or a name without an explicit default tag.
    short_name = model_name.split(":")[0]
    if model_name not in model_names and not any(
        name.split(":")[0] == short_name for name in model_names
    ):
        raise RuntimeError(
            f"Ollama model '{model_name}' is not downloaded. "
            f"Run: ollama pull {model_name}"
        )


def create_embeddings(texts: List[str]) -> List[List[float]]:
    """Create embeddings with Ollama's /api/embed endpoint."""
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": texts},
        timeout=180,
    )
    response.raise_for_status()
    data = response.json()
    vectors = data.get("embeddings")
    if not vectors or len(vectors) != len(texts):
        raise RuntimeError("Ollama returned an unexpected embedding response.")
    return vectors


def generate_answer(prompt: str) -> str:
    """Generate a non-streaming answer using the configured Ollama chat model."""
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json={
            "model": CHAT_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0},
        },
        timeout=300,
    )
    response.raise_for_status()
    message = response.json().get("message", {})
    answer = message.get("content", "").strip()
    if not answer:
        raise RuntimeError("Ollama returned an empty answer.")
    return answer


# ---------------------------------------------------------------------
# PDF extraction and text chunking
# ---------------------------------------------------------------------

def split_text(text: str) -> List[str]:
    """Split text into overlapping character chunks."""
    text = " ".join(text.split())
    if not text:
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + CHUNK_SIZE, text_length)

        # Prefer ending at a word boundary when possible.
        if end < text_length:
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        next_start = max(end - CHUNK_OVERLAP, start + 1)
        start = next_start

    return chunks


def extract_pdf_chunks(pdf_path: str) -> Tuple[List[str], List[Dict]]:
    """Extract PDF text and preserve the original filename and 1-based page."""
    reader = PdfReader(pdf_path)
    texts: List[str] = []
    metadatas: List[Dict] = []
    source_name = Path(pdf_path).name

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        if not page_text.strip():
            continue

        for chunk in split_text(page_text):
            texts.append(chunk)
            metadatas.append({
                "source": source_name,
                "page": page_number,
            })

    if not texts:
        raise ValueError(
            "No readable text was extracted from this PDF. "
            "It may be scanned; OCR would be needed."
        )

    return texts, metadatas


# ---------------------------------------------------------------------
# Index the uploaded PDF in ChromaDB
# ---------------------------------------------------------------------

def process_pdf(pdf_path: str) -> str:
    global collection, active_pdf_name

    if not pdf_path:
        return "Please upload a PDF file first."

    try:
        check_ollama_connection()
        check_model_available(EMBED_MODEL)

        texts, metadatas = extract_pdf_chunks(pdf_path)
        vectors = create_embeddings(texts)

        # Replace the previous collection so results cannot mix PDFs.
        collection_name = "company_handbook"
        try:
            chroma_client.delete_collection(collection_name)
        except Exception:
            pass

        collection = chroma_client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        ids = [f"chunk_{i}_{uuid.uuid4().hex[:8]}" for i in range(len(texts))]
        collection.add(
            ids=ids,
            documents=texts,
            embeddings=vectors,
            metadatas=metadatas,
        )

        active_pdf_name = Path(pdf_path).name
        return (
            f"PDF processed successfully!\n"
            f"File: {active_pdf_name}\n"
            f"Chunks stored: {len(texts)}\n"
            f"Embedding dimensions: {len(vectors[0])}"
        )

    except requests.RequestException as exc:
        return (
            "Could not communicate with Ollama. Check that Ollama is running "
            f"and the required model is available.\nDetails: {exc}"
        )
    except Exception as exc:
        return f"PDF processing failed: {exc}"


# ---------------------------------------------------------------------
# Retrieval and grounded question answering
# ---------------------------------------------------------------------

def ask_pdf(question: str) -> str:
    if not question or not question.strip():
        return "Please enter a question."

    if collection is None or collection.count() == 0:
        return "Please upload and process a PDF before asking a question."

    try:
        check_ollama_connection()
        check_model_available(CHAT_MODEL)

        query_vector = create_embeddings([question.strip()])[0]
        result = collection.query(
            query_embeddings=[query_vector],
            n_results=min(TOP_K, collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]

        if not documents:
            return "Information not found in the documents."

        context_parts = []
        source_lines = []

        for index, (document, metadata) in enumerate(
            zip(documents, metadatas), start=1
        ):
            source = metadata.get("source", "Unknown PDF")
            page = metadata.get("page", "Unknown")
            context_parts.append(
                f"[{index}]\n"
                f"Source: {source}\n"
                f"Page: {page}\n"
                f"Content: {document}"
            )
            source_lines.append(f"[{index}] {source} — Page {page}")

        context = "\n\n".join(context_parts)

        prompt = f"""
You are a document-grounded question-answering assistant.

Follow these rules strictly:
1. Answer only with facts explicitly supported by the CONTEXT.
2. Do not use outside knowledge or make assumptions.
3. If the context does not contain the answer, reply exactly:
   Information not found in the documents.
4. For each factual statement, cite the supporting context number,
   using citations such as [1] or [2].
5. Do not invent source names or page numbers.

CONTEXT:
{context}

QUESTION:
{question.strip()}

ANSWER:
""".strip()

        answer = generate_answer(prompt)

        # Add source details independently of the model's generated wording.
        sources_text = "\n\nSources:\n" + "\n".join(source_lines)
        return answer + sources_text

    except requests.RequestException as exc:
        return f"Ollama request failed. Check that Ollama is running.\nDetails: {exc}"
    except Exception as exc:
        return f"Could not answer the question: {exc}"


# ---------------------------------------------------------------------
# Gradio user interface
# ---------------------------------------------------------------------

with gr.Blocks(title="PDF RAG – Grounded Question Answering") as demo:
    gr.Markdown(
        """
        # PDF RAG – Grounded Question Answering

        Upload a PDF, process it into searchable chunks, and ask questions.
        Answers are generated from the retrieved PDF content with source details.
        """
    )

    with gr.Row():
        pdf_input = gr.File(
            label="Upload a PDF document",
            file_types=[".pdf"],
            type="filepath",
        )

    process_button = gr.Button("Process PDF", variant="primary")
    status_output = gr.Textbox(
        label="Processing status",
        lines=4,
        interactive=False,
    )

    gr.Markdown("## Ask questions about your PDF")
    question_input = gr.Textbox(
        label="Your question",
        placeholder="Example: What are the office working hours?",
        lines=2,
    )
    ask_button = gr.Button("Get Answer", variant="primary")
    answer_output = gr.Textbox(
        label="Grounded answer and sources",
        lines=12,
        interactive=False,
    )

    process_button.click(
        fn=process_pdf,
        inputs=pdf_input,
        outputs=status_output,
    )
    ask_button.click(
        fn=ask_pdf,
        inputs=question_input,
        outputs=answer_output,
    )
    question_input.submit(
        fn=ask_pdf,
        inputs=question_input,
        outputs=answer_output,
    )


if __name__ == "__main__":
    print("Starting PDF RAG application...")
    print(f"Ollama server: {OLLAMA_BASE_URL}")
    print(f"Embedding model: {EMBED_MODEL}")
    print(f"Chat model: {CHAT_MODEL}")
    demo.launch()
