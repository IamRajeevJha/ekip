from typing import Annotated
import math

from fastapi import APIRouter, Body, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.models.document_index import DocumentChunk, DocumentIndex
from app.schemas.indexing import (
    DocumentIndexInspection,
    EmbeddingVectorInspection,
    IndexRequest,
    IndexResponse,
    IndexedChunkInspection,
    SearchRequest,
    SearchResponse,
    SearchResult,
)
from app.services.document_service import DocumentService
from app.services.embedding_provider import EmbeddingProviderError, OllamaEmbeddingProvider
from app.services.indexing_service import IndexingError, IndexingService
from app.services.rankers import RankerError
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
        extraction_duration_ms=generation.extraction_duration_ms,
        chunking_duration_ms=generation.chunking_duration_ms,
        embedding_duration_ms=generation.embedding_duration_ms,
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


@router.get(
    "/documents/{document_id}/chunks",
    response_model=DocumentIndexInspection,
    summary="Inspect indexed chunks and embedding metadata",
    description="Show the selected chunking configuration, stage timings, chunk text and metadata, embedding dimension/norm, and a small vector preview without returning full vectors.",
)
def inspect_document_index(
    document_id: int,
    service: IndexingService = Depends(get_indexing_service),
    offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
):
    """Return chunk and embedding diagnostics for the latest document index."""
    generation = service.status(document_id)
    if generation is None:
        raise HTTPException(status_code=404, detail="Document has not been indexed")
    chunks = service.db.scalars(
        select(DocumentChunk)
        .where(DocumentChunk.document_index_id == generation.id)
        .order_by(DocumentChunk.chunk_index)
        .offset(offset)
        .limit(limit + 1)
    ).all()
    page = chunks[:limit]
    inspected = []
    for chunk in page:
        vector = chunk.embedding
        if isinstance(vector, str):
            vector = [float(value) for value in vector.strip("[]").split(",") if value]
        values = [float(value) for value in vector]
        inspected.append(IndexedChunkInspection(
            chunk_id=chunk.id, chunk_index=chunk.chunk_index, text=chunk.text,
            start_char=chunk.start_char, end_char=chunk.end_char,
            content_hash=chunk.content_hash, metadata=chunk.chunk_metadata,
            embedding_dimensions=len(values),
            embedding_norm=round(math.sqrt(sum(value * value for value in values)), 6),
            embedding_preview=[round(value, 6) for value in values[:8]],
        ))
    return DocumentIndexInspection(
        document_id=document_id, index_id=generation.id, status=generation.status,
        provider=generation.provider_name, model=generation.model_name,
        model_revision=generation.model_revision, dimensions=generation.dimensions,
        chunk_count=generation.chunk_count, chunking_config=generation.chunking_config,
        extraction_duration_ms=generation.extraction_duration_ms,
        chunking_duration_ms=generation.chunking_duration_ms,
        embedding_duration_ms=generation.embedding_duration_ms,
        chunks=inspected, offset=offset, limit=limit, has_more=len(chunks) > limit,
    )


@router.get(
    "/documents/{document_id}/chunks/{chunk_index}/embedding",
    response_model=EmbeddingVectorInspection,
    summary="Inspect a chunk's complete embedding vector",
    description="Return the full numeric embedding for one chunk, along with its model and dimension metadata. Intended for local diagnostics.",
)
def inspect_chunk_embedding(document_id: int, chunk_index: int, service: IndexingService = Depends(get_indexing_service)):
    """Return the complete stored vector for one chunk in the latest index."""
    generation = service.status(document_id)
    if generation is None:
        raise HTTPException(status_code=404, detail="Document has not been indexed")
    chunk = service.db.scalar(select(DocumentChunk).where(
        DocumentChunk.document_index_id == generation.id,
        DocumentChunk.chunk_index == chunk_index,
    ))
    if chunk is None:
        raise HTTPException(status_code=404, detail="Chunk not found in the latest index")
    vector = chunk.embedding
    if isinstance(vector, str):
        vector = [float(value) for value in vector.strip("[]").split(",") if value]
    values = [float(value) for value in vector]
    return EmbeddingVectorInspection(
        document_id=document_id, index_id=generation.id, chunk_id=chunk.id,
        chunk_index=chunk.chunk_index, provider=generation.provider_name,
        model=generation.model_name, dimensions=len(values), vector=values,
    )


@router.delete("/documents/{document_id}", summary="Delete document index", description="Remove all persisted chunks and embedding generations for a document.")
def delete_document_index(document_id: int, service: IndexingService = Depends(get_indexing_service)):
    """Delete all index generations for a document without deleting its source files."""
    return {"document_id": document_id, "deleted_generations": service.delete_index(document_id)}


@router.post("/search", response_model=SearchResponse, summary="Search indexed chunks", description="Search active current-version chunks with dense cosine retrieval, full-corpus BM25 lexical retrieval, or hybrid reciprocal-rank fusion. Optionally rerank the candidates with the configured local cross-encoder. BM25 does not embed the query; score_type identifies the returned score.")
def search_index(request: SearchRequest, service: IndexingService = Depends(get_indexing_service)):
    """Return ranked chunks with document and version provenance."""
    try:
        hits, ranking = service.search(
            request.query, request.top_k, request.document_id, request.category,
            request.min_similarity, request.search_type, request.reranker, request.ranker,
        )
    except EmbeddingProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except RankerError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    results = [
        SearchResult(
            chunk_id=hit.chunk.id,
            document_id=hit.document.id,
            document_version_id=hit.index.document_version_id,
            document_version=hit.document.current_version,
            document_title=hit.document.title,
            category=hit.document.category,
            chunk_index=hit.chunk.chunk_index,
            text=hit.chunk.text,
            start_char=hit.chunk.start_char,
            end_char=hit.chunk.end_char,
            metadata=hit.chunk.chunk_metadata,
            similarity=hit.similarity,
            rank_score=hit.score,
            score_type=hit.score_type,
            embedding_model=hit.index.model_name,
        )
        for hit in hits
    ]
    return SearchResponse(
        query=request.query,
        model=service.embeddings.model_name if ranking.get("query_embedding") else None,
        model_revision=getattr(service.embeddings, "model_revision", None) if ranking.get("query_embedding") else None,
        result_count=len(results),
        ranking=ranking,
        results=results,
    )
