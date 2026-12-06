from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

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


app = FastAPI(title="Enterprise RAG Document Management", version="1.0.0", lifespan=lifespan)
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
