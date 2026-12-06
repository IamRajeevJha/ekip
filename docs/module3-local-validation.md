# Module 3 Local Embedding Validation

Run date: 2026-12-06 (Asia/Kolkata)

## Local model

- Runtime: Ollama 0.40.13
- Model: `embeddinggemma:latest`
- Local model digest: `85462619ee721b466c5927d109d4cb765861907d5417b9109caebc4e614679f1`
- Vector dimensions: 768
- Provider endpoint: local Ollama `/api/embed`

## Actual content and flow

The smoke test converted the repository's actual `docs/architecture.md` and `docs/REQUIREMENTS.md` content into PDF and DOCX files. It processed them through document upload/storage, PDF/DOCX extraction, chunking, local embedding, vector persistence, cosine search, grounded Q&A, and suggested question generation. It used in-memory SQLite and removed the temporary uploaded files afterward.

- Documents indexed: 2
- Chunks persisted: 17
- Indexing elapsed: 20.46 seconds
- Query `STORAGE_ROOT` returned `architecture-sample.pdf` first (cosine similarity 0.3751).
- Query `Ollama pgvector` returned `requirements-sample.docx` first (cosine similarity 0.3891).
- Both vectors were non-empty, finite, and 768 dimensions.
- Chat model: `llama3.1:8b` (`46e0c10c039e`), configured with a 4,096-token context; it used 5.6 GB resident model memory in Ollama. Grounded Q&A elapsed 61.66 seconds on this CPU-only laptop.
- The answer cited a retrieved requirements excerpt with `[S2]`. The application used its extractive fallback after the local model abstained despite matching retrieved context.
- Q&A usage: 746 prompt tokens, 14 completion tokens, 760 total. The trace measured 2.63 seconds for query embedding, 2.54 seconds for vector matching, and 51.56 seconds for generation.
- Three suggested questions were generated; usage was 2,251 prompt tokens and 64 completion tokens.

This confirms local execution, not semantic-quality benchmarking. The cited response records the abstention fallback behavior when the model declines to answer despite retrieved text.

## Database integration limit

The local Docker engine was unavailable during validation, so the PostgreSQL/pgvector service was not started and the PostgreSQL-specific nearest-neighbor query was not exercised here. The application schema, extension initialization, and query path are implemented; validate them by starting the pgvector-enabled Compose service with `docker compose up -d postgres` and running the API integration suite against that database.

Repeat the local-model smoke test with:

```powershell
ollama pull embeddinggemma
ollama pull llama3.1:8b
python scripts/validate_local_indexing.py
```
