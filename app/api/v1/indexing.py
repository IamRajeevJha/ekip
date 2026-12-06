from typing import Annotated

from fastapi import APIRouter, Body, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.models.document_index import DocumentIndex
from app.schemas.indexing import IndexRequest, IndexResponse, SearchRequest, SearchResponse, SearchResult
from app.services.document_service import DocumentService
from app.services.embedding_provider import EmbeddingProviderError, OllamaEmbeddingProvider
from app.services.indexing_service import IndexingError, IndexingService
from app.services.storage_service import StorageService
from app.storage.local_storage import LocalStorage

router = APIRouter(prefix="/indexing", tags=["indexing"])


def get_documents(db: Annotated[Session, Depends(get_db)]) -> DocumentService:
    """Build document access for the request's configured storage backend."""
    return DocumentService(db, StorageService(LocalStorage(settings.storage_root)))


def get_embedding_provider():
    """Build the configured local embedding provider."""
    if settings.embedding_provider.lower() != "ollama":
        raise HTTPException(status_code=503, detail=f"Unsupported embedding provider: {settings.embedding_provider}")
    return OllamaEmbeddingProvider()


def get_indexing_service(
    db: Annotated[Session, Depends(get_db)],
    documents: Annotated[DocumentService, Depends(get_documents)],
    embeddings=Depends(get_embedding_provider),
) -> IndexingService:
    """Create the index orchestration service for one request."""
    return IndexingService(db, documents, embeddings)


def _response(generation: DocumentIndex) -> IndexResponse:
    return IndexResponse(
        index_id=generation.id,
        document_id=generation.document_id,
        document_version_id=generation.document_version_id,
        status=generation.status,
        is_active=generation.is_active,
        provider=generation.provider_name,
        model=generation.model_name,
        model_revision=generation.model_revision,
        dimensions=generation.dimensions,
        chunk_count=generation.chunk_count,
        chunking_config=generation.chunking_config,
        error_message=generation.error_message,
        created_at=generation.created_at,
        completed_at=generation.completed_at,
    )


@router.post(
    "/documents/{document_id}",
    response_model=IndexResponse,
    summary="Index a stored document",
    description="Extract the current version, chunk it, generate local embeddings, and persist chunks and vectors. The operation is idempotent for the same version, model, and chunking settings.",
)
def index_document(
    document_id: int,
    request: IndexRequest | None = Body(default=None),
    service: IndexingService = Depends(get_indexing_service),
):
    """Create or return the active index generation for a document version."""
    try:
        generation = service.index_document(document_id, request)
    except EmbeddingProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except IndexingError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _response(generation)


@router.get(
    "/documents/{document_id}/status",
    response_model=IndexResponse,
    summary="Get document indexing status",
    description="Return the latest generation state, chunk count, embedding model identity, timestamps, and any recorded processing error.",
)
def get_index_status(document_id: int, service: IndexingService = Depends(get_indexing_service)):
    """Return the latest indexing generation and any recorded failure."""
    generation = service.status(document_id)
    if generation is None:
        raise HTTPException(status_code=404, detail="Document has not been indexed")
    return _response(generation)


@router.delete("/documents/{document_id}", summary="Delete document index", description="Remove all persisted chunks and embedding generations for a document.")
def delete_document_index(document_id: int, service: IndexingService = Depends(get_indexing_service)):
    """Delete all index generations for a document without deleting its source files."""
    return {"document_id": document_id, "deleted_generations": service.delete_index(document_id)}


@router.post("/search", response_model=SearchResponse, summary="Search indexed chunks", description="Embed a query with the configured local model and return the nearest active chunks for that model.")
def search_index(request: SearchRequest, service: IndexingService = Depends(get_indexing_service)):
    """Return ranked chunks with document and version provenance."""
    try:
        vectors, hits = service.search(request.query, request.top_k, request.document_id, request.category, request.min_similarity)
    except EmbeddingProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    results = [
        SearchResult(
            chunk_id=chunk.id,
            document_id=document.id,
            document_version_id=index.document_version_id,
            document_version=document.current_version,
            document_title=document.title,
            category=document.category,
            chunk_index=chunk.chunk_index,
            text=chunk.text,
            start_char=chunk.start_char,
            end_char=chunk.end_char,
            metadata=chunk.chunk_metadata,
            similarity=similarity,
            embedding_model=index.model_name,
        )
        for chunk, index, document, similarity in hits
    ]
    return SearchResponse(
        query=request.query,
        model=service.embeddings.model_name,
        model_revision=getattr(service.embeddings, "model_revision", None),
        result_count=len(results),
        results=results,
    )
