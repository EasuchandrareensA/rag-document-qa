# Project Description

**Project title:** RAG Document Q&A — Evidence-Grounded Document Assistant

**Problem:** Finding a specific fact inside multiple documents is time-consuming. General-purpose language models may answer from prior knowledge rather than the supplied files.

**Solution:** A document assistant that extracts content from TXT, searchable PDF and DOCX files, creates overlapping passages, retrieves semantically similar passages, and optionally uses Gemini to answer from those passages. It displays source evidence for transparency.

**Core features:**
- Multi-document ingestion for TXT, searchable PDF and DOCX.
- Overlapping chunk creation with configurable chunk size.
- Semantic retrieval using Sentence Transformers and cosine similarity.
- Top-K retrieval and adjustable similarity threshold.
- Gemini grounded-answer mode and API-key-free Search only mode.
- Session chat history and downloadable conversation transcript.
- Visible source filenames, passages and similarity scores.
- Automated tests for core logic and failure conditions.

**Current scope:** Local Streamlit prototype. Uploaded files are temporary. Scanned-PDF OCR, persistent vector database, user authentication and production deployment are not included.
