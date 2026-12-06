from typing import Any

from pydantic import BaseModel, Field


class ChunkingRequest(BaseModel):
    text: str = Field(min_length=1, description="Extracted UTF-8 text to split into chunks")
    file_name: str | None = Field(default=None, description="Document filename used by automatic strategy selection")
    file_type: str | None = Field(default=None, description="Document extension or MIME type")
    document_metadata: dict[str, Any] = Field(default_factory=dict, description="Per-document chunking configuration and metadata")
    strategy: str = Field(default="auto", min_length=1, description="Registered chunking strategy; auto selects from document details")
    chunk_size: int = Field(default=1000, ge=1, le=20000, description="Maximum chunk size in characters, or words for token strategy")
    chunk_overlap: int = Field(default=100, ge=0, le=5000, description="Overlap in characters, or words for token strategy")
    semantic_threshold: float = Field(default=0.15, ge=0, le=1, description="Minimum lexical similarity for grouping sentences in semantic mode")


class TextChunk(BaseModel):
    index: int
    text: str
    start_char: int
    end_char: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChunkingResponse(BaseModel):
    selected_strategy: str
    chunk_count: int
    chunks: list[TextChunk]


class StoredDocumentChunkingRequest(BaseModel):
    """Optional per-run overrides when chunking a document already in storage."""

    strategy: str | None = Field(default=None, min_length=1, description="Override the document's configured strategy")
    chunk_size: int | None = Field(default=None, ge=1, le=20000, description="Override the configured chunk size")
    chunk_overlap: int | None = Field(default=None, ge=0, le=5000, description="Override the configured overlap")
    semantic_threshold: float | None = Field(default=None, ge=0, le=1, description="Override the semantic strategy threshold")
