"""Simple keyword-based document search for the RAG demo."""

import re
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DOCS_FOLDER = PROJECT_DIR / "docs"
STOP_WORDS = {
    "a", "an", "the", "is", "in", "of", "to", "do", "not", "who",
    "can", "and", "with", "for", "on", "by", "it", "i", "my", "what",
    "how", "are", "does", "this", "that", "from", "as", "be",
}


def load_documents(folder=DOCS_FOLDER):
    """Read .txt files in a folder and return {filename: content}."""
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Documents folder was not found: {folder}")

    documents = {}
    for path in sorted(folder.glob("*.txt")):
        content = path.read_text(encoding="utf-8").strip()
        if content:
            documents[path.name] = content
    return documents


def split_into_chunks(text):
    """Split text into sentence-like chunks, handling ., ? and !."""
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]


def normalize(word):
    """Lowercase a token and remove surrounding punctuation."""
    token = re.sub(r"[^a-z0-9]", "", word.lower())
    if token.endswith("s") and len(token) > 3:
        token = token[:-1]
    return token


def tokenize(text):
    """Return meaningful normalized words from text."""
    return {
        token for word in re.findall(r"[a-zA-Z0-9]+", text)
        if (token := normalize(word)) and token not in STOP_WORDS
    }


def score(question, chunk):
    """Count meaningful words shared by the question and a chunk."""
    return len(tokenize(question) & tokenize(chunk))


def find_best_chunks(question, documents, top_k=3):
    """Return up to top_k keyword matches as (score, filename, text)."""
    if not question.strip():
        raise ValueError("Please enter a question.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    matches = []
    for filename, content in documents.items():
        for chunk in split_into_chunks(content):
            points = score(question, chunk)
            if points > 0:
                matches.append((points, filename, chunk))

    matches.sort(key=lambda item: item[0], reverse=True)
    return matches[:top_k]


def find_best_chunk(question, documents):
    """Backward-compatible helper returning the single best match."""
    matches = find_best_chunks(question, documents, top_k=1)
    if not matches:
        return None, None, 0
    points, filename, chunk = matches[0]
    return filename, chunk, points


if __name__ == "__main__":
    try:
        docs = load_documents()
        question = input("Ask a question: ")
        matches = find_best_chunks(question, docs)
        if not matches:
            print("No keyword matches found. Try rephrasing your question.")
        else:
            for points, source, chunk in matches:
                print(f"\n[{points} matching words] {source}:\n{chunk}")
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")
