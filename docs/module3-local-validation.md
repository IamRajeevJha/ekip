# Module 3 Local Embedding Validation

Run date: 2026-12-06 (Asia/Kolkata)

## Local model

- Runtime: Ollama 0.40.13
- Model: `embeddinggemma:latest`
- Local model digest: `85462619ee721b466c5927d109d4cb765861907d5417b9109caebc4e614679f1`
- Vector dimensions: 768
- Provider endpoint: local Ollama `/api/embed`

## Actual content and flow

The smoke test converted the repository's actual `docs/architecture.md` and `docs/REQUIREMENTS.md` content into temporary PDF and DOCX files. It processed them through the document upload/storage path, PDF/DOCX text extraction, chunking, local embedding, vector persistence, and cosine search. The test used a temporary SQLite database so it did not modify the application database.

- Documents indexed: 2
- Chunks persisted: 16
- Indexing elapsed: 4.15 seconds
- Query `STORAGE_ROOT` returned `architecture-sample.pdf` first (cosine similarity 0.3751).
- Query `Ollama pgvector` returned `requirements-sample.docx` first (cosine similarity 0.3899).
- Both vectors were non-empty, finite, and 768 dimensions.

## Database integration limit

The local Docker engine was unavailable during validation, so the PostgreSQL/pgvector service was not started and the PostgreSQL-specific nearest-neighbor query was not exercised here. The application schema, extension initialization, and query path are implemented; validate them by starting the pgvector-enabled Compose service with `docker compose up -d postgres` and running the API integration suite against that database.

Repeat the local-model smoke test with:

```powershell
ollama pull embeddinggemma
python scripts/validate_local_indexing.py
```
