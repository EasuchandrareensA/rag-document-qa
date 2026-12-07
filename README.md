# RAG Document Q&A — Evidence-Grounded Document Assistant

A learning-focused Retrieval-Augmented Generation (RAG) application. Upload or load multiple documents, retrieve relevant passages using semantic embeddings, and optionally ask Google's Gemini model to generate an answer grounded in those passages.

## Features

- **Document ingestion:** TXT, searchable PDF and DOCX files.
- **Chunking:** configurable word-based passages with overlap to preserve context.
- **Semantic retrieval:** `all-MiniLM-L6-v2` sentence embeddings and cosine similarity.
- **Retrieval controls:** top-K passage count and minimum similarity threshold.
- **Two modes:** Search only (no LLM key required) and Gemini answer.
- **Evidence display:** source filename, passage text and similarity score.
- **Conversation UI:** session chat history, clear-history control and transcript download.
- **Interview material:** architecture, project description, interview questions and demo plan in `interview/`.
- **Tests:** core chunking, loading, validation and grounding behaviour.

## Architecture

```text
TXT / searchable PDF / DOCX
          |
          v
     Text extraction
          |
          v
 Overlapping text chunks
          |
          v
 Sentence Transformer embeddings
          |
          v
 Question embedding + cosine similarity
          |
          v
 Top-K passages + relevance threshold
          |
          +--------------------+
          |                    |
      Search only          Gemini mode
          |                    |
          v                    v
   Show evidence       Grounded prompt to Gemini
          |                    |
          +----------+---------+
                     v
          Answer + source passages
```

## Requirements

- Python 3.10+
- Internet access for first-time model download and Gemini API calls
- Gemini API key only for Gemini answer mode

## Windows setup (PowerShell)

Open the extracted project folder in VS Code:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation, use `.venv\Scripts\python.exe` in place of `py`.

## Configure Gemini (optional)

1. Create an API key in [Google AI Studio](https://aistudio.google.com/apikey).
2. Copy `.env.example` to a new file named `.env`.
3. Put your key in `.env` as `GEMINI_API_KEY=your_actual_key`.
4. Choose a model that is currently available to your API account using `GEMINI_MODEL`.
5. Keep `.env` private. It is ignored by Git.

The supplied model setting is a starting example, not a guarantee that the model is enabled for every account. If Gemini reports that a model is unavailable, select an available model in Google AI Studio and update `.env`. Never paste your key into source code, screenshots, chat, or GitHub.

Alternatively, use Streamlit secrets by creating `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "your_actual_key"
GEMINI_MODEL = "your_available_model_name"
```

Do not commit `secrets.toml`.

## Run the application

```powershell
py -m streamlit run app.py
```

The app opens in your browser. Select Search only to use retrieval without Gemini. Select Gemini answer to generate an answer from the retrieved passages.

## Run command-line tools

```powershell
py search.py
py search_embeddings.py
py answer.py
```

## Add sample documents

Place `.txt`, searchable `.pdf`, or `.docx` files in `docs/`. The included examples are `crypto.txt`, `polling.txt` and `python.txt`. You can also upload files through the Streamlit sidebar. Uploaded files are temporary to the app session and are not copied permanently into `docs/`.

## Run tests

```powershell
py -m pytest -q
```

Tests do not call Gemini or download the embedding model. The live Gemini integration and full semantic retrieval still need to be checked in your own environment with dependencies, internet access, a valid key and an available model.

## Important concepts

- **Embedding:** a numeric vector representing text.
- **Chunk:** a smaller passage extracted from a document.
- **Overlap:** repeated words shared by neighbouring chunks to reduce context loss at boundaries.
- **Cosine similarity:** a vector similarity measure used to rank passages. A score such as `0.72` is not a 72% probability of correctness.
- **Top-K:** maximum number of highest-ranked passages returned.
- **Threshold:** minimum similarity required to keep a passage. It must be tuned against representative examples; no single threshold is universally correct.
- **Grounding:** asking the language model to answer only from retrieved passages and abstain if evidence is insufficient. This reduces hallucination risk but cannot guarantee zero hallucinations.

## Limitations (be transparent in interviews)

- Scanned PDFs are image-based and need OCR; OCR is not included.
- Chunking is word-based and may split semantic units imperfectly.
- Passage embeddings are cached in process memory; there is no persistent vector database yet.
- Similarity scores are retrieval signals, not answer confidence or factual accuracy.
- Uploaded files are temporary and there is no authentication or multi-user data isolation for a public deployment.
- Gemini availability, quota and model names depend on the user's Google AI Studio/API account.

## Future roadmap

1. OCR for scanned PDFs.
2. Persistent vector store (FAISS or Chroma) with metadata and incremental indexing.
3. Hybrid retrieval (keyword + dense vector) and a reranker.
4. Retrieval evaluation with Recall@K, Precision@K and MRR.
5. Answer evaluation for faithfulness, relevance and abstention quality.
6. Authentication, per-user document isolation, upload limits and deployment monitoring.

## Interview preparation

Read `interview/INTERVIEW_PREPARATION.md` and `interview/PROJECT_DESCRIPTION.md`. Practice explaining the full flow and demonstrate the app with both a supported question and an unrelated question. Only claim features you have personally run and can explain.
