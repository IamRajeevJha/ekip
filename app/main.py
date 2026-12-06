from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.v1.router import api_router
from app.core.database import init_db
from app.core.exceptions import DocumentNotFoundError, DuplicateDocumentError, InvalidDocumentError, StorageError
from app.services.sample_data_service import seed_sample_data


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database tables when the application starts."""
    init_db()
    seed_sample_data()
    yield


description = """A local-first document question-answering service. Upload or seed documents, inspect extraction and chunks, index them with local embeddings, then retrieve grounded answers with citations and a visible RAG trace.

### Architecture

![Enterprise RAG architecture](/docs/assets/architecture.svg)

[Open the architecture diagram](/docs/assets/architecture.svg)

### User interaction

![Admin and user interaction flows](/docs/assets/user-interaction.svg)

[Open the user interaction diagram](/docs/assets/user-interaction.svg)

### Retrieval modes

- **dense** — query embedding and cosine similarity.
- **bm25** — full active-document text search; the query is not embedded.
- **hybrid** — independent dense and BM25 result lists fused with reciprocal rank fusion.
- Optional **cross_encoder** reranking can reorder results from any search mode when its local model is installed and cached.

Use `search_type` and `reranker` in chat and indexing search requests. The API exposes retrieved score types, candidates, citations, and execution traces. The prototype has no authentication; use only in a trusted environment.
"""

openapi_tags = [
    {"name": "documents", "description": "Upload, version, list, update, and remove source documents and their metadata."},
    {"name": "chunking", "description": "Extract and preview document chunks; choose per-document chunking strategies and settings."},
    {"name": "indexing", "description": "Generate embeddings, inspect indexes, and search with dense, BM25, or hybrid retrieval. Optional cross-encoder reranking is configurable per request."},
    {"name": "chat", "description": "Ask grounded questions, receive citations and RAG traces, generate suggestions, and inspect usage metrics."},
]

app = FastAPI(
    title="Enterprise RAG Document Management", version="1.0.0",
    description=description, openapi_tags=openapi_tags, lifespan=lifespan,
)
app.mount(
    "/docs/assets",
    StaticFiles(directory=Path(__file__).resolve().parents[1] / "docs" / "assets"),
    name="documentation-assets",
)
app.include_router(api_router, prefix="/api/v1")


@app.exception_handler(DocumentNotFoundError)
async def not_found_handler(request: Request, exc: DocumentNotFoundError):
    """Render missing document errors as HTTP 404 responses."""
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(DuplicateDocumentError)
async def duplicate_handler(request: Request, exc: DuplicateDocumentError):
    """Render duplicate upload errors as HTTP 409 responses."""
    return JSONResponse(status_code=409, content={"detail": str(exc)})


@app.exception_handler(InvalidDocumentError)
async def invalid_document_handler(request: Request, exc: InvalidDocumentError):
    """Render invalid file errors as HTTP 422 responses."""
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.exception_handler(StorageError)
async def storage_error_handler(request: Request, exc: StorageError):
    """Render storage failures as HTTP 500 responses."""
    return JSONResponse(status_code=500, content={"detail": str(exc)})
