import json
from typing import Annotated

from fastapi import APIRouter, Body, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.schemas.chunking import (
    ChunkingRequest,
    ChunkingResponse,
    StoredDocumentChunkingRequest,
)
from app.services.document_service import DocumentService
from app.services.document_text_extraction_service import (
    DocumentTextExtractionService,
    TextExtractionError,
)
from app.services.chunking_service import ChunkingService
from app.services.storage_service import StorageService
from app.storage.local_storage import LocalStorage

router = APIRouter(prefix="/chunking", tags=["chunking"])
service = ChunkingService()
text_extractor = DocumentTextExtractionService()


def get_document_service(db: Annotated[Session, Depends(get_db)]) -> DocumentService:
    """Build a request-scoped service for reading stored document versions."""
    return DocumentService(db, StorageService(LocalStorage(settings.storage_root)))


@router.get("/strategies", summary="List chunking strategies", description="List the chunking strategies supported for an individual document request.")
def list_chunking_strategies():
    """Return the available chunking strategies and automatic selection behavior."""
    return {
        "strategies": list(service.strategy_names),
        "automatic_selection": {
            "markdown": "Markdown heading-aware chunks",
            "code": "Code block-aware chunks",
            "other": "Recursive paragraph and sentence chunks",
        },
        "stored_document_formats": ["PDF", "DOCX", "UTF-8 text and source files"],
    }


@router.post("/preview", response_model=ChunkingResponse, summary="Chunk extracted document text", description="Preview chunks for extracted text. The strategy and sizing can be overridden per request or supplied under document_metadata.chunking.")
def preview_chunks(request: ChunkingRequest):
    """Chunk document text using the explicit or document-selected strategy."""
    try:
        strategy, chunks = service.chunk(request)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ChunkingResponse(selected_strategy=strategy, chunk_count=len(chunks), chunks=chunks)


@router.post(
    "/documents/{document_id}",
    response_model=ChunkingResponse,
    summary="Extract and chunk a stored document",
    description="Read the current stored document version, extract PDF, DOCX, or UTF-8 text, then chunk it using saved document metadata and optional run-time overrides.",
)
def chunk_stored_document(
    document_id: int,
    overrides: StoredDocumentChunkingRequest | None = Body(default=None),
    documents: DocumentService = Depends(get_document_service),
):
    """Extract and chunk a stored document using its saved configuration."""
    document = documents.get(document_id)
    version, content = documents.file(document_id)
    try:
        text = text_extractor.extract(version.file_name, content)
        metadata = json.loads(document.custom_metadata or "{}")
        if not isinstance(metadata, dict):
            metadata = {}
        request_values = {
            "text": text,
            "file_name": version.file_name,
            "file_type": version.file_type,
            "document_metadata": metadata,
            "strategy": "auto",
        }
        if overrides:
            request_values.update({key: value for key, value in overrides.model_dump(exclude_unset=True).items() if value is not None})
        strategy, chunks = service.chunk(ChunkingRequest(**request_values))
    except TextExtractionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ChunkingResponse(selected_strategy=strategy, chunk_count=len(chunks), chunks=chunks)
