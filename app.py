"""Streamlit UI for a source-grounded document Q&A assistant."""
import os
import hashlib
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from answer import answer_from_results
from search_embeddings import DOCS_FOLDER, load_chunks, search

st.set_page_config(page_title="RAG Document Q&A", page_icon="📚", layout="wide")
st.title("📚 RAG Document Q&A")
st.caption("Ask questions across your documents. Inspect the retrieved evidence behind every answer.")


def get_api_key():
    try:
        return st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", ""))
    except (FileNotFoundError, AttributeError):
        return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")


def safe_filename(name):
    return Path(name).name.replace("..", "_")


with st.sidebar:
    st.header("📄 Documents")
    uploads = st.file_uploader("Upload documents", type=["txt", "pdf", "docx"], accept_multiple_files=True,
                               help="Supported formats: TXT, searchable PDF and DOCX.")
    st.caption("Uploaded documents are held in this app session's temporary workspace.")
    st.divider()
    st.header("🔎 Retrieval")
    top_k = st.slider("Source passages", 1, 8, 4)
    min_score = st.slider("Minimum similarity", 0.0, 0.9, 0.25, 0.05,
                          help="A starting threshold, not a probability. Tune against your own test questions.")
    mode = st.radio("Answer mode", ["Gemini answer", "Search only"])
    st.divider()
    st.header("⚙️ Chunking")
    max_words = st.slider("Words per passage", 50, 250, 120, 10)
    overlap = st.slider("Overlap words", 0, min(80, max_words - 1), min(25, max_words - 1), 5)

# Stable per-session upload directory; avoid deleting another Streamlit session's files.
if "upload_dir" not in st.session_state:
    st.session_state.upload_dir = tempfile.mkdtemp(prefix="rag_qa_")
upload_dir = Path(st.session_state.upload_dir)
if uploads:
    for uploaded in uploads:
        name = safe_filename(uploaded.name)
        data = uploaded.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        registry = st.session_state.setdefault("upload_hashes", {})
        if registry.get(name) != digest:
            (upload_dir / name).write_bytes(data)
            registry[name] = digest
    docs_folder = upload_dir
else:
    docs_folder = DOCS_FOLDER

try:
    chunks = load_chunks(docs_folder, max_words=max_words, overlap=overlap)
except Exception as exc:
    chunks = []
    st.error(f"Could not read documents: {exc}")

if chunks:
    names = sorted({name for name, _ in chunks})
    st.success(f"Ready to search {len(names)} document(s): {', '.join(names)} · {len(chunks)} passages")
else:
    st.warning("No readable documents found. Add files to docs/ or upload TXT, PDF, or DOCX files.")

if "history" not in st.session_state:
    st.session_state.history = []

question = st.chat_input("Ask a question about your documents...")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    try:
        with st.spinner("Finding relevant passages..."):
            results = search(question, chunks, top_k=top_k, min_score=min_score)
            if mode == "Search only":
                response = "Search completed. Review the retrieved passages below." if results else "I couldn't find relevant information in the available documents."
            else:
                response = answer_from_results(question, results, api_key=get_api_key())
        st.session_state.history.append({"role": "assistant", "content": response, "sources": results})
    except Exception as exc:
        st.error(f"Request failed: {exc}")
        st.info("For Gemini mode, verify your API key, model name, internet connection and API access. Search only does not require a key.")

for item in st.session_state.history:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])
        if item["role"] == "assistant" and item.get("sources"):
            with st.expander(f"📚 Retrieved sources ({len(item['sources'])})", expanded=True):
                for idx, (score, source, passage) in enumerate(item["sources"], 1):
                    st.markdown(f"**{idx}. {source}** · similarity `{score:.3f}`")
                    st.write(passage)

if st.session_state.history:
    col1, col2 = st.columns(2)
    with col1:
        transcript = "\n\n".join(f"{m['role'].title()}: {m['content']}" for m in st.session_state.history)
        st.download_button("⬇️ Download conversation", transcript, "rag_conversation.txt", "text/plain")
    with col2:
        if st.button("🧹 Clear conversation"):
            st.session_state.history = []
            st.rerun()

with st.expander("🧠 How this RAG system works"):
    st.markdown("""
    1. **Ingestion:** read TXT, searchable PDF and DOCX files.
    2. **Chunking:** split long text into overlapping passages to preserve context.
    3. **Embedding:** encode passages and the question with `all-MiniLM-L6-v2`.
    4. **Retrieval:** rank passages by cosine similarity and apply a relevance threshold.
    5. **Generation:** optionally send only retrieved passages to Gemini with a grounded-answer instruction.
    6. **Evidence:** display source filenames, passage text and similarity scores for inspection.
    """)
st.caption("Prototype note: scanned PDFs need OCR; uploaded files are temporary and are not permanently added to docs/.")
