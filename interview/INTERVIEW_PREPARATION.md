# RAG Document Q&A — Interview Preparation

## 30-second project explanation

I built a document question-answering application using Retrieval-Augmented Generation (RAG). It ingests TXT, searchable PDF and DOCX files, splits content into overlapping passages, converts passages and questions into embeddings using the `all-MiniLM-L6-v2` Sentence Transformer, and ranks passages with cosine similarity. If relevant evidence is found, the app can send those passages to Google's Gemini model to generate an answer grounded in the documents. The UI displays source passages and similarity scores so users can inspect the evidence. It also offers a Search only mode that works without an LLM API key.

## Architecture / data flow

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

## Main technologies and why

- **Python:** application and retrieval logic.
- **Streamlit:** quick interactive web interface and session chat history.
- **Sentence Transformers:** creates dense vector embeddings from text.
- **all-MiniLM-L6-v2:** compact sentence embedding model suitable for semantic similarity experiments.
- **Cosine similarity:** ranks query and passage vectors by directional similarity. A score is not a probability of correctness.
- **Google Gemini API:** generates a natural-language response using retrieved context.
- **pypdf / python-docx:** extracts text from searchable PDFs and DOCX files.
- **pytest:** automated tests for chunking, loading, validation and grounding safeguards.

## Likely interview questions and concise answers

### 1. What is RAG?
Retrieval-Augmented Generation combines information retrieval with language-model generation. The system retrieves relevant external content first and supplies it as context to the model.

### 2. Why use RAG instead of sending the whole document to Gemini?
Retrieval can reduce irrelevant context, focus the model on evidence, and make source inspection easier. For large corpora, it can also reduce prompt size.

### 3. What are embeddings?
Embeddings are numeric vectors representing text. Texts with related meaning may have vectors that are close under a similarity measure.

### 4. What is cosine similarity?
It measures the cosine of the angle between two vectors. In this project it is used to rank passages against the question. It is not a confidence percentage.

### 5. Why chunk documents?
A full document may be too large or contain unrelated topics. Smaller passages improve retrieval focus and make it possible to provide only relevant evidence.

### 6. Why overlap chunks?
A fact can cross a chunk boundary. Overlap repeats a small amount of text so important context is less likely to be split apart.

### 7. What does top-K mean?
It is the maximum number of highest-ranked passages returned for a question.

### 8. What is the relevance threshold?
It discards passages whose similarity score is below a configured value. The threshold must be tuned on representative questions; it is not universal.

### 9. How do you reduce hallucinations?
Only send retrieved passages, explicitly instruct the model to use only that context, tell it to say when evidence is insufficient, and show source passages. These measures reduce risk but do not guarantee zero hallucinations.

### 10. What is the difference between keyword and semantic search?
Keyword search looks for overlapping terms. Semantic search compares vector representations and can retrieve related wording even when exact terms differ.

### 11. Why show sources?
Users can verify where an answer came from, assess relevance, and spot retrieval errors.

### 12. What are the limitations?
Scanned PDFs need OCR; sentence/chunk boundaries are approximate; similarity thresholds need evaluation; the local prototype does not use a persistent vector database; Gemini availability and quotas depend on the API account.

### 13. What would you improve next?
Add OCR, persistent vector storage such as FAISS/Chroma, metadata filters, hybrid keyword-plus-vector retrieval, reranking, evaluation metrics, authentication, and deployment monitoring.

### 14. How would you evaluate retrieval quality?
Create a labelled set of questions with relevant source passages. Measure Recall@K, Precision@K and Mean Reciprocal Rank, then tune chunk size, overlap, top-K and threshold.

### 15. How would you evaluate generated answers?
Check factual correctness against source documents, citation/source support, answer relevance and abstention when evidence is missing. Include human review for important use cases.

## Be accurate in your interview

- Say that the app supports TXT, searchable PDF and DOCX; scanned PDF OCR is not implemented.
- Say that the project uses in-memory passage embeddings with a small cache, not a production vector database.
- Say that the Gemini call is live only when a valid API key, available model and quota are configured.
- Do not claim zero hallucinations, production scale, authentication, cloud deployment or measured accuracy unless you implement and verify them.
- Explain the code and demonstrate it live. Do not list tools you cannot explain.

## Demo plan

1. Run Search only and ask a question answered in `docs/crypto.txt`.
2. Show the retrieved source and similarity score.
3. Ask an unrelated question and show that the relevance threshold rejects weak matches.
4. Switch to Gemini answer and demonstrate a grounded answer if API access is configured.
5. Upload a small PDF or DOCX and repeat a question based on its content.
6. Explain chunk overlap, top-K, cosine similarity and limitations.
