from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from app.schemas.chunking import StoredDocumentChunkingRequest


class IndexRequest(StoredDocumentChunkingRequest):
    """Optional chunking overrides for indexing a stored document version."""


class IndexResponse(BaseModel):
    index_id: int
    document_id: int
    document_version_id: int
    status: str
    is_active: bool
    provider: str
    model: str
    model_revision: str | None
    dimensions: int | None
    chunk_count: int
    extraction_duration_ms: int = 0
    chunking_duration_ms: int = 0
    embedding_duration_ms: int = 0
    chunking_config: dict[str, Any]
    error_message: str | None
    created_at: datetime | None
    completed_at: datetime | None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=10000)
    top_k: int = Field(default=5, ge=1, le=100)
    document_id: int | None = Field(default=None, ge=1)
    category: str | None = None
    min_similarity: float | None = Field(default=None, ge=-1, le=1)
    search_type: str | None = Field(default=None, pattern="^(dense|bm25|hybrid)$")
    reranker: str | None = Field(default=None, pattern="^(none|cross_encoder)$")
    ranker: str | None = Field(default=None, pattern="^(cosine|bm25|hybrid_rrf|cross_encoder)$", exclude=True)


class SearchResult(BaseModel):
    chunk_id: int
    document_id: int
    document_version_id: int
    document_version: int
    document_title: str
    category: str | None
    chunk_index: int
    text: str
    start_char: int
    end_char: int
    metadata: dict[str, Any]
    similarity: float | None
    rank_score: float
    score_type: str
    embedding_model: str


class SearchResponse(BaseModel):
    query: str
    model: str | None
    model_revision: str | None
    result_count: int
    ranking: dict[str, Any] = Field(default_factory=dict)
    results: list[SearchResult]


class IndexedChunkInspection(BaseModel):
    chunk_id: int
    chunk_index: int
    text: str
    start_char: int
    end_char: int
    content_hash: str
    metadata: dict[str, Any]
    embedding_dimensions: int
    embedding_norm: float
    embedding_preview: list[float]


class DocumentIndexInspection(BaseModel):
    document_id: int
    index_id: int
    status: str
    provider: str
    model: str
    model_revision: str | None
    dimensions: int | None
    chunk_count: int
    chunking_config: dict[str, Any]
    extraction_duration_ms: int
    chunking_duration_ms: int
    embedding_duration_ms: int
    chunks: list[IndexedChunkInspection]
    offset: int
    limit: int
    has_more: bool


class EmbeddingVectorInspection(BaseModel):
    document_id: int
    index_id: int
    chunk_id: int
    chunk_index: int
    provider: str
    model: str
    dimensions: int
    vector: list[float]
