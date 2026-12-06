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

### Run API tests

Install development dependencies and run the same test suite used by GitHub Actions:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The GitHub Actions workflow runs these tests automatically for pushes and pull requests, and can also be started manually from the **Actions** tab. Each test name appears in the job log; the run summary shows total, passed, failed, and skipped counts. The JUnit XML report is available as the `api-test-results` artifact.
