import io
import os
import re
from typing import List, Dict

import numpy as np
import streamlit as st
import fitz  # PyMuPDF
import requests
from sentence_transformers import SentenceTransformer

st.set_page_config(
    page_title="PDF Chat AI",
    page_icon="📚",
    layout="wide",
)

st.title("📚 PDF Chat AI")
st.write("Upload one or more PDFs, then ask questions about their contents.")
st.caption("Private-by-default local document search. Your PDFs are processed in this app session.")

@st.cache_resource(show_spinner="Loading the text-embedding model (first run may take a minute)...")
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def extract_pdf_pages(uploaded_file) -> List[Dict]:
    """Extract selectable text from a PDF, preserving page numbers."""
    data = uploaded_file.getvalue()
    pages = []
    with fitz.open(stream=data, filetype="pdf") as document:
        for page_no, page in enumerate(document, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append({
                    "source": uploaded_file.name,
                    "page": page_no,
                    "text": text,
                })
    return pages


def make_chunks(pages: List[Dict], words_per_chunk: int = 180, overlap: int = 35):
    chunks = []
    step = max(1, words_per_chunk - overlap)
    for page in pages:
        words = re.sub(r"\s+", " ", page["text"]).split()
        for start in range(0, len(words), step):
            part = words[start:start + words_per_chunk]
            if not part:
                continue
            chunks.append({
                "source": page["source"],
                "page": page["page"],
                "text": " ".join(part),
            })
            if start + words_per_chunk >= len(words):
                break
    return chunks


def build_search_index(chunks):
    model = load_embedding_model()
    texts = [c["text"] for c in chunks]
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")
    return vectors


def retrieve(question, chunks, vectors, top_k=4):
    model = load_embedding_model()
    query = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")[0]
    scores = vectors @ query
    best = np.argsort(scores)[::-1][:min(top_k, len(chunks))]
    return [
        {**chunks[i], "score": float(scores[i])}
        for i in best
    ]


def ask_ollama(question: str, passages: List[Dict], model_name: str, base_url: str):
    """Optional local LLM answer generation through Ollama."""
    context = "\n\n".join(
        f"[{p['source']} | page {p['page']}]\n{p['text']}"
        for p in passages
    )
    prompt = f"""You are a careful assistant answering questions about uploaded documents.
Use only the context below. If the answer is not present, say that the documents do not
contain enough information. Do not invent facts. Cite the source filename and page number.

DOCUMENT CONTEXT:
{context}

QUESTION:
{question}

Give a clear, concise answer with source citations."""
    response = requests.post(
        f"{base_url.rstrip('/')}/api/generate",
        json={"model": model_name, "prompt": prompt, "stream": False},
        timeout=180,
    )
    response.raise_for_status()
    return response.json().get("response", "").strip()


with st.sidebar:
    st.header("⚙️ Settings")
    answer_mode = st.radio(
        "Answer mode",
        ["Find relevant passages", "Generate an AI answer (Ollama)"],
        help="Passage search works without a generative AI model. Ollama runs a local language model.",
    )
    top_k = st.slider("Number of passages to retrieve", 1, 8, 4)
    if answer_mode.startswith("Generate"):
        ollama_model = st.text_input("Ollama model", value="llama3.2")
        ollama_url = st.text_input("Ollama URL", value="http://localhost:11434")
        st.caption("Install Ollama and pull the selected model before using this mode.")

uploads = st.file_uploader(
    "Choose PDF files",
    type=["pdf"],
    accept_multiple_files=True,
)

if uploads:
    if st.button("📖 Process documents", type="primary"):
        all_pages = []
        errors = []
        progress = st.progress(0)
        for i, file in enumerate(uploads):
            try:
                all_pages.extend(extract_pdf_pages(file))
            except Exception as exc:
                errors.append(f"{file.name}: {exc}")
            progress.progress((i + 1) / len(uploads))

        chunks = make_chunks(all_pages)
        if not chunks:
            st.error("No selectable text was found. This app currently needs text-based PDFs; scanned PDFs require OCR.")
            for error in errors:
                st.warning(error)
        else:
            try:
                vectors = build_search_index(chunks)
                st.session_state["chunks"] = chunks
                st.session_state["vectors"] = vectors
                st.session_state["documents"] = sorted({p["source"] for p in all_pages})
                st.session_state["chat"] = []
                st.success(
                    f"Processed {len(st.session_state['documents'])} PDF(s) "
                    f"and indexed {len(chunks)} text passages."
                )
            except Exception as exc:
                st.error(f"Could not create the search index: {exc}")
        for error in errors:
            st.warning(error)

if "chunks" in st.session_state:
    st.success("Ready to chat with: " + ", ".join(st.session_state["documents"]))
    question = st.chat_input("Ask something about your PDF...")
    if question:
        with st.spinner("Searching your documents..."):
            passages = retrieve(
                question,
                st.session_state["chunks"],
                st.session_state["vectors"],
                top_k=top_k,
            )
            if answer_mode.startswith("Generate"):
                try:
                    answer = ask_ollama(
                        question, passages, ollama_model, ollama_url
                    )
                except requests.RequestException as exc:
                    answer = (
                        "I couldn't connect to Ollama. Check that Ollama is running, "
                        f"the model is installed, and the URL is correct. Details: {exc}"
                    )
            else:
                answer = "Here are the most relevant passages I found in your documents."

            st.session_state["chat"].append({
                "question": question,
                "answer": answer,
                "passages": passages,
            })

    for item in st.session_state.get("chat", []):
        with st.chat_message("user"):
            st.markdown(item["question"])
        with st.chat_message("assistant"):
            st.markdown(item["answer"])
            for n, passage in enumerate(item["passages"], start=1):
                with st.expander(
                    f"Source {n}: {passage['source']} — page {passage['page']} "
                    f"(similarity {passage['score']:.2f})"
                ):
                    st.write(passage["text"])

    if st.button("Clear chat"):
        st.session_state["chat"] = []
        st.rerun()
else:
    st.info("Upload PDF files above and click **Process documents** to begin.")
    st.markdown(
        """
        **What this project includes**
        - Multiple-PDF upload
        - Text extraction with page references
        - Semantic search using sentence embeddings
        - Optional AI-generated answers through local Ollama
        - Source passages so you can verify answers
        """
    )

st.divider()
st.caption("Built with Streamlit · PyMuPDF · Sentence Transformers · NumPy · Optional Ollama")
