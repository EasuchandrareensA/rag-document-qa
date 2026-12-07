"""Semantic retrieval for the RAG Document Q&A application."""
from pathlib import Path
import re
from functools import lru_cache


PROJECT_DIR = Path(__file__).resolve().parent
DOCS_FOLDER = PROJECT_DIR / "docs"
MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_TOP_K = 4
DEFAULT_MIN_SCORE = 0.25
_model = None


def get_model():
    """Load the sentence-transformer once per Python process."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def split_into_chunks(text, max_words=120, overlap=25):
    """Create readable, overlapping word chunks while preserving context."""
    words = re.findall(r"\S+", text.strip())
    if not words:
        return []
    if max_words < 1 or overlap < 0 or overlap >= max_words:
        raise ValueError("Use max_words >= 1 and 0 <= overlap < max_words.")
    chunks, start = [], 0
    while start < len(words):
        chunk = " ".join(words[start:start + max_words]).strip()
        if chunk:
            chunks.append(chunk)
        if start + max_words >= len(words):
            break
        start += max_words - overlap
    return chunks


def load_chunks(folder=DOCS_FOLDER, max_words=120, overlap=25):
    """Load TXT, PDF and DOCX documents into (filename, passage) pairs."""
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Documents folder was not found: {folder}")
    chunks = []
    for path in sorted(folder.iterdir()):
        suffix = path.suffix.lower()
        if not path.is_file() or suffix not in {".txt", ".pdf", ".docx"}:
            continue
        if suffix == ".txt":
            content = path.read_text(encoding="utf-8")
        elif suffix == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            content = "\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            from docx import Document
            document = Document(str(path))
            content = "\n".join(p.text for p in document.paragraphs)
        for passage in split_into_chunks(content, max_words=max_words, overlap=overlap):
            chunks.append((path.name, passage))
    return chunks


@lru_cache(maxsize=16)
def _encode_passages(passages_tuple):
    """Cache passage embeddings for repeated questions in the same session."""
    return get_model().encode(list(passages_tuple), convert_to_tensor=True, normalize_embeddings=True)


def search(question, chunks, top_k=DEFAULT_TOP_K, min_score=DEFAULT_MIN_SCORE):
    """Return (similarity, filename, passage) tuples above the threshold."""
    if not question or not question.strip():
        raise ValueError("Please enter a question.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if not 0 <= min_score <= 1:
        raise ValueError("min_score must be between 0 and 1.")
    if not chunks:
        return []
    passages = tuple(text for _, text in chunks)
    vectors = _encode_passages(passages)
    model = get_model()
    question_vector = model.encode(question, convert_to_tensor=True, normalize_embeddings=True)
    from sentence_transformers import util
    scores = util.cos_sim(question_vector, vectors)[0]
    ranked = sorted(range(len(passages)), key=lambda i: float(scores[i]), reverse=True)
    results = []
    for i in ranked:
        value = float(scores[i])
        if value >= min_score:
            results.append((value, chunks[i][0], chunks[i][1]))
        if len(results) >= top_k:
            break
    return results


if __name__ == "__main__":
    corpus = load_chunks()
    query = input("Ask a question: ")
    for score, source, passage in search(query, corpus):
        print(f"\n[{score:.3f}] {source}: {passage}")
