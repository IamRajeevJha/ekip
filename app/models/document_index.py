from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, ForeignKey, Index, Integer, JSON, String, Text, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


class DocumentIndex(Base):
    """One idempotent embedding generation for one immutable file version."""

    __tablename__ = "document_indices"
    __table_args__ = (
        UniqueConstraint("document_version_id", "config_fingerprint", name="uq_document_index_generation"),
        Index("ix_document_indices_document_active", "document_id", "is_active"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    document_version_id: Mapped[int] = mapped_column(ForeignKey("document_versions.id", ondelete="CASCADE"), index=True)
    config_fingerprint: Mapped[str] = mapped_column(String(64))
    chunking_config: Mapped[dict[str, Any]] = mapped_column(JSON)
    provider_name: Mapped[str] = mapped_column(String(64))
    model_name: Mapped[str] = mapped_column(String(255))
    model_revision: Mapped[str | None] = mapped_column(String(128), nullable=True)
    dimensions: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="PROCESSING", index=True)
    is_active: Mapped[bool] = mapped_column(default=False, index=True)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    extraction_duration_ms: Mapped[int] = mapped_column(Integer, default=0)
    chunking_duration_ms: Mapped[int] = mapped_column(Integer, default=0)
    embedding_duration_ms: Mapped[int] = mapped_column(Integer, default=0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    chunks: Mapped[list["DocumentChunk"]] = relationship(back_populates="index", cascade="all, delete-orphan")


class DocumentChunk(Base):
    """A persisted chunk and its model-generated vector for retrieval."""

    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("document_index_id", "chunk_index", name="uq_document_chunk_index"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    document_index_id: Mapped[int] = mapped_column(ForeignKey("document_indices.id", ondelete="CASCADE"), index=True)
    chunk_index: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    start_char: Mapped[int] = mapped_column(Integer)
    end_char: Mapped[int] = mapped_column(Integer)
    chunk_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    content_hash: Mapped[str] = mapped_column(String(64), index=True)
    embedding: Mapped[list[float]] = mapped_column(Vector())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    index: Mapped[DocumentIndex] = relationship(back_populates="chunks")
