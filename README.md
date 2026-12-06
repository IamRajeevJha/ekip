# ekip
Production-grade Enterprise Knowledge Intelligence Platform using RAG, hybrid search, reranking, and LLMs.

## Module 1: Document Management

The initial document management API is implemented with FastAPI, SQLAlchemy 2.0, PostgreSQL configuration, and local filesystem storage. See [docs/architecture.md](docs/architecture.md) and [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) for the module scope and design.

### Run locally

Requirements: Python 3.10 or newer. The default configuration uses SQLite and local file storage, so PostgreSQL is optional for a quick start.

#### PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn app.main:app --reload
```

#### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
uvicorn app.main:app --reload
```

To use PostgreSQL, start the included database with `docker compose up -d postgres`, copy `.env.example` to `.env`, and keep the example `DATABASE_URL` or update it for your database. Then start the API with `uvicorn app.main:app --reload`. The API creates its tables on startup.

Open `http://127.0.0.1:8000/docs` for Swagger UI or `http://127.0.0.1:8000/redoc` for ReDoc. The API base path is `/api/v1`; document routes are under `/api/v1/documents`.

## Module 2: Document Chunking

`POST /api/v1/chunking/documents/{document_id}` reads and chunks a stored document's current version. PDF and Word DOCX files are parsed automatically, along with UTF-8 text and source files. Saved settings under `custom_metadata.chunking` are applied per document, and request fields can override them for a single run. Scanned PDFs without a text layer return a clear extraction error; OCR is not included.

`POST /api/v1/chunking/preview` remains available for callers that already extracted text. Use `strategy: "auto"` (the default) to choose Markdown-aware chunking for `.md` files, code-aware chunking for known source-code extensions, or recursive prose chunking otherwise. You can set a strategy explicitly: `fixed_size`, `token` (word-count chunks), `sentence`, `paragraph`, `recursive`, `markdown`, `code`, or `semantic` (sentence grouping by lexical similarity; no model downloads or external embedding service required).

Per-document defaults can be supplied in `document_metadata.chunking`; top-level request fields override those values. Example:

```json
{
  "text": "First paragraph.\n\nSecond paragraph.",
  "file_name": "handbook.txt",
  "document_metadata": {
    "chunking": {"strategy": "paragraph", "chunk_size": 1000, "chunk_overlap": 100}
  }
}
```

Both chunking endpoints return the chosen strategy, total chunk count, chunk text, character offsets, and strategy metadata. `GET /api/v1/chunking/strategies` lists supported choices and stored-document formats. Swagger documents all endpoints.

Chunking algorithms use a strategy interface in `app/services/chunking_strategies.py`. To add a strategy, implement `ChunkingStrategy.split(text, options)` and register the instance with `ChunkingService.register_strategy`; the strategy catalog and API then recognize its name without adding dispatch logic to the service.

## Module 3: Local Embeddings and Vector Search

Module 3 persists indexed chunks and their embeddings in PostgreSQL with pgvector. It uses a local Ollama model by default through an `EmbeddingProvider` interface. Configure `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL`, `EMBEDDING_TIMEOUT_SECONDS`, `EMBEDDING_BATCH_SIZE`, and `EMBEDDING_KEEP_ALIVE` in `.env`; changing the model creates a separate index generation, and search only returns vectors compatible with the currently configured model revision and dimensions.

### Architecture

![Enterprise RAG architecture](docs/assets/architecture.svg)

### User and Admin interaction

![Admin and user interaction flows](docs/assets/user-interaction.svg)

The diagrams are also displayed in Swagger UI at `http://127.0.0.1:8000/docs`. That page uses the OpenAPI description and tags to explain the API workflow and retrieval modes.

### Bundled sample data

The repository includes a fictional handbook at `resources/sample_employee_handbook.md`. On API startup, the app adds and indexes this document when the database has no active documents and the configured local embedding model is available. If Ollama is unavailable, the document is still uploaded and can be indexed later from Admin. Set `SEED_SAMPLE_DATA=false` to disable first-run seeding. The sample contains no real company or employee data.

The RAG search supports three independent retrieval modes: `dense` uses the configured local embedding model and cosine similarity; `bm25` searches all active current-version chunk text with Okapi BM25 and does not call the embedding model; `hybrid` runs dense and full-corpus BM25 retrieval separately, then combines their result lists using reciprocal rank fusion (RRF). `SEARCH_TYPE` sets the default (default `dense`); `/api/v1/chat/ask` and `/api/v1/indexing/search` accept `search_type` per request. `RERANKER_CANDIDATE_MULTIPLIER` controls how many candidates each retriever gathers before final selection. `min_similarity` is applied only to dense mode. Search results report `score_type` and `rank_score`; `similarity` is the cosine score when dense retrieval produced one, and is null for BM25-only matches.

An optional `cross_encoder` reranker can reorder results from any search type. Set `SEARCH_RERANKER=cross_encoder` for the server default or send `reranker: "cross_encoder"` per request. The response includes the actual score and score type, and dense cosine similarity when available. Search traces show candidate counts from each retriever, the selected reranker, and its scores. The previous `ranker` request field is retained as a compatibility alias.

Cross-encoder support is optional. Install `requirements-ranker.txt`, then download the configured model once to the local Hugging Face cache (the runtime loads cached files only):

```powershell
python -m pip install -r requirements-ranker.txt
python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
```

Set `CROSS_ENCODER_MODEL` to that cached model name or a local model directory. `SEARCH_RERANKER` selects the server default; per-request reranker choices override it. The default is `none`, so the optional model is not loaded unless selected.

### Install and run the local model

Install Ollama on the laptop, start its local service, then download the configured model once:

```powershell
ollama pull embeddinggemma
ollama pull llama3.1:8b
```

The application generates document and query embeddings locally. Model weights are downloaded separately; document text is not sent to a cloud embedding provider by default. Set `EMBEDDING_MODEL` in `.env` to switch models.

### Validate with real documents and the model

This opt-in smoke test converts the repository's actual architecture and requirements content into PDF and DOCX files, then extracts, chunks, embeds, persists, and searches them using the configured local models. It also runs grounded Q&A with citations and generates suggested questions. It uses an in-memory SQLite database and deletes its temporary uploaded files, so it does not alter your application database.

```powershell
python scripts/validate_local_indexing.py
```

The script reports both models/revisions, vector dimensions, indexing and Q&A time, token usage, and checks retrieval, answer citations, and grounded suggestions. GitHub Actions uses fake embedding/chat providers so CI does not download or start a model.

The latest executed model and retrieval evidence is recorded in [docs/module3-local-validation.md](docs/module3-local-validation.md).

### API endpoints

- `POST /api/v1/indexing/documents/{document_id}` indexes the current document version. Repeating the same request and configuration is idempotent.
- `GET /api/v1/indexing/documents/{document_id}/status` returns the latest generation, model identity, progress, and failures.
- `DELETE /api/v1/indexing/documents/{document_id}` removes all of the document's chunk and vector generations.
- `POST /api/v1/indexing/search` supports dense, full-corpus BM25, and hybrid RRF search, with optional cross-encoder reranking and document/version provenance.
- `GET /api/v1/indexing/documents/{document_id}/chunks` shows each stored chunk, offsets, strategy metadata, embedding dimensions/norm, and a short vector preview. It also reports extraction, chunking, and embedding times.
- `GET /api/v1/indexing/documents/{document_id}/chunks/{chunk_index}/embedding` returns the complete vector for one chunk for local diagnostics.

### Grounded questions and usage metrics

Module 3 also includes anonymous RAG question answering. Configure `CHAT_PROVIDER` and `CHAT_MODEL` (default `ollama` and `llama3.1:8b`); chat calls use the same local Ollama service URL as the embedding provider. Pull the chat model once with `ollama pull llama3.1:8b`. `CHAT_NUM_CTX` limits the local context window (default 4096, adjustable for available memory); `CHAT_MIN_SIMILARITY` sets the default relevance floor (0.2), which each question can override. Answers use retrieved chunks, include source citations, and report prompt/completion token counts. Conversations are assigned an anonymous ID and the latest turns are used as context. Suggested questions are generated from active indexed documents.

- `POST /api/v1/chat/ask` answers a question and returns citations, latency, and token usage.
- Each chat answer includes a `trace` showing query embedding when used, the selected search mode, dense/BM25 candidate counts, optional reranking, context assembly, and model generation, including scores, source chunk IDs, model, tokens, and stage timings.
- `GET /api/v1/chat/suggestions` generates questions from active indexed content.
- `GET /api/v1/chat/conversations/{conversation_id}` returns persisted conversation turns.
- `GET /api/v1/chat/metrics` reports question outcomes, prompt/completion/total tokens, latency, model breakdown, and recent activity.

### Streamlit interface

Install the optional UI dependencies and run Streamlit in a second terminal while the API and Ollama are running:

```powershell
python -m pip install -r requirements-ui.txt
$env:API_BASE_URL = "http://127.0.0.1:8000"
streamlit run streamlit_app.py
```

The UI has a **User** tab for suggested questions, cited Q&A, and an expandable RAG execution trace. The **Admin** tab previews extracted chunks before indexing; lets an admin edit title/category/tags/custom metadata or upload a new version; and provides per-document chunk text, complete embedding inspection, reindex, and confirmed deletion. It also shows token/latency metrics and a searchable **API catalog** generated from the running API's OpenAPI schema, with endpoint parameters, request/response schemas, and a Swagger UI link. Both tabs are unauthenticated as requested. Keep the API/UI on a trusted local machine or network; this prototype does not enforce access control.

For PostgreSQL vector persistence, start the included pgvector-enabled service with `docker compose up -d postgres`, configure `.env` from `.env.example`, and start the API. SQLite is used by the automated test suite and the local-model smoke test; PostgreSQL/pgvector integration requires Docker Desktop to be running.

### Run API tests

Install development dependencies and run the same test suite used by GitHub Actions:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The GitHub Actions workflow runs these tests automatically for pushes and pull requests, and can also be started manually from the **Actions** tab. Each test name appears in the job log; the run summary shows total, passed, failed, and skipped counts. The JUnit XML report is available as the `api-test-results` artifact.

### Postman collection

Import the collection and environment JSON files from `postman/` into Postman, then select **Enterprise RAG - Local**. Start the API before sending requests. The upload requests need a local file selected in their form-data `file` field; a successful single-file upload saves `documentId` and `versionNumber` in the active environment for the remaining requests.
