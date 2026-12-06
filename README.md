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

### Run API tests

Install development dependencies and run the same test suite used by GitHub Actions:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The GitHub Actions workflow runs these tests automatically for pushes and pull requests, and can also be started manually from the **Actions** tab. Each test name appears in the job log; the run summary shows total, passed, failed, and skipped counts. The JUnit XML report is available as the `api-test-results` artifact.
