"""Coordinate extraction, chunking, local embedding, persistence, and search."""

from datetime import datetime, timezone
import hashlib
import json
import time

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.document_index import DocumentChunk, DocumentIndex
from app.repositories.indexing_repository import IndexingRepository
from app.schemas.chunking import ChunkingRequest
from app.schemas.indexing import IndexRequest
from app.services.chunking_service import ChunkingService
from app.services.document_service import DocumentService
from app.services.document_text_extraction_service import DocumentTextExtractionService
from app.services.embedding_provider import EmbeddingProvider, EmbeddingProviderError
from app.services.rankers import rank_hits


class IndexingError(RuntimeError):
    """Raised when an indexing generation cannot be completed."""


class IndexingService:
    """Run a repeatable index generation for the current stored document version."""

    def __init__(
        self,
        db: Session,
        documents: DocumentService,
        embeddings: EmbeddingProvider,
        extractor: DocumentTextExtractionService | None = None,
        chunker: ChunkingService | None = None,
    ):
        self.db = db
        self.documents = documents
        self.embeddings = embeddings
        self.extractor = extractor or DocumentTextExtractionService()
        self.chunker = chunker or ChunkingService()
        self.repository = IndexingRepository(db)

    def index_document(self, document_id: int, overrides: IndexRequest | None = None) -> DocumentIndex:
        """Extract, chunk, embed, and persist an idempotent current-version index."""
        document = self.documents.get(document_id)
        version, content = self.documents.file(document_id)
        try:
            metadata = json.loads(document.custom_metadata or "{}")
        except (TypeError, json.JSONDecodeError) as exc:
            raise IndexingError(f"Document metadata is invalid JSON: {exc}") from exc
        if not isinstance(metadata, dict):
            metadata = {}
        saved_chunking = metadata.get("chunking", {})
        if not isinstance(saved_chunking, dict):
            saved_chunking = {}
        override_values = overrides.model_dump(exclude_unset=True, exclude_none=True) if overrides else {}

        requested_strategy = override_values.get("strategy") or saved_chunking.get("strategy") or "auto"
        strategy_name = self.chunker.select_strategy(requested_strategy, version.file_name, version.file_type)
        chunk_config = {
            "strategy": strategy_name,
            "chunk_size": override_values.get("chunk_size", saved_chunking.get("chunk_size", 1000)),
            "chunk_overlap": override_values.get("chunk_overlap", saved_chunking.get("chunk_overlap", 100)),
            "semantic_threshold": override_values.get("semantic_threshold", saved_chunking.get("semantic_threshold", 0.15)),
        }
        config_data = {
            "provider": self.embeddings.provider_name,
            "model": self.embeddings.model_name,
            "model_revision": getattr(self.embeddings, "model_revision", None),
            "chunking": chunk_config,
        }
        fingerprint = hashlib.sha256(json.dumps(config_data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        generation = self.repository.get_generation(version.id, fingerprint)
        if generation and generation.status == "COMPLETED" and generation.is_active:
            return generation
        if generation and generation.status == "PROCESSING":
            raise IndexingError("An index generation with this configuration is already processing")

        now = datetime.now(timezone.utc)
        if generation is None:
            generation = DocumentIndex(
                document_id=document.id,
                document_version_id=version.id,
                config_fingerprint=fingerprint,
                chunking_config=chunk_config,
                provider_name=self.embeddings.provider_name,
                model_name=self.embeddings.model_name,
                model_revision=config_data["model_revision"],
                status="PROCESSING",
                is_active=False,
                started_at=now,
            )
            self.repository.create_generation(generation)
        else:
            generation.status = "PROCESSING"
            generation.is_active = False
            generation.error_message = None
            generation.started_at = now
            generation.completed_at = None
            generation.chunks.clear()
        self.db.commit()
        generation_id = generation.id
        extraction_duration_ms = chunking_duration_ms = embedding_duration_ms = 0

        try:
            step_started = time.perf_counter()
            text = self.extractor.extract(version.file_name, content)
            extraction_duration_ms = round((time.perf_counter() - step_started) * 1000)
            chunk_request = ChunkingRequest(
                text=text,
                file_name=version.file_name,
                file_type=version.file_type,
                document_metadata=metadata,
                **chunk_config,
            )
            step_started = time.perf_counter()
            selected_strategy, chunks = self.chunker.chunk(chunk_request)
            chunking_duration_ms = round((time.perf_counter() - step_started) * 1000)
            texts = [chunk.text for chunk in chunks]
            step_started = time.perf_counter()
            vectors = self.embeddings.embed(texts)
            embedding_duration_ms = round((time.perf_counter() - step_started) * 1000)
            if len(vectors) != len(chunks):
                raise IndexingError("Embedding provider returned a different number of vectors than chunks")
            dimensions = len(vectors[0]) if vectors else 0
            if not dimensions or any(len(vector) != dimensions for vector in vectors):
                raise IndexingError("Embedding provider returned empty or inconsistent vector dimensions")
            persisted_chunks = [
                DocumentChunk(
                    chunk_index=chunk.index,
                    text=chunk.text,
                    start_char=chunk.start_char,
                    end_char=chunk.end_char,
                    chunk_metadata={**chunk.metadata, "strategy": selected_strategy},
                    content_hash=hashlib.sha256(chunk.text.encode("utf-8")).hexdigest(),
                    embedding=vector,
                )
                for chunk, vector in zip(chunks, vectors)
            ]
            generation = self.db.get(DocumentIndex, generation_id)
            self.repository.save_chunks(generation, persisted_chunks, dimensions)
            self.repository.activate(generation)
            generation.error_message = None
            generation.extraction_duration_ms = extraction_duration_ms
            generation.chunking_duration_ms = chunking_duration_ms
            generation.embedding_duration_ms = embedding_duration_ms
            generation.completed_at = datetime.now(timezone.utc)
            self.db.commit()
            return generation
        except Exception as exc:
            self.db.rollback()
            failed = self.db.get(DocumentIndex, generation_id)
            if failed is not None:
                failed.status = "FAILED"
                failed.is_active = False
                failed.error_message = str(exc)[:4000]
                failed.extraction_duration_ms = extraction_duration_ms
                failed.chunking_duration_ms = chunking_duration_ms
                failed.embedding_duration_ms = embedding_duration_ms
                failed.completed_at = datetime.now(timezone.utc)
                self.db.commit()
            if isinstance(exc, (IndexingError, EmbeddingProviderError)):
                raise
            raise IndexingError(str(exc)) from exc

    def status(self, document_id: int) -> DocumentIndex | None:
        """Return the latest index status after confirming the document exists."""
        self.documents.get(document_id)
        return self.repository.get_latest_status(document_id)

    def delete_index(self, document_id: int) -> int:
        """Remove all index generations for a document while preserving source files."""
        self.documents.get(document_id)
        count = self.repository.delete_document_indexes(document_id)
        self.db.commit()
        return count

    def search(self, query: str, top_k: int, document_id: int | None = None, category: str | None = None, min_similarity: float | None = None, ranker: str | None = None):
        """Embed a query, retrieve cosine candidates, and apply the selected ranker."""
        query_vectors = self.embeddings.embed([query])
        if len(query_vectors) != 1:
            raise EmbeddingProviderError("Embedding provider did not return one vector for the query")
        hits = self.repository.search(
            query_vectors[0],
            min(top_k * settings.reranker_candidate_multiplier, 1000),
            self.embeddings.provider_name,
            self.embeddings.model_name,
            getattr(self.embeddings, "model_revision", None),
            document_id,
            category,
        )
        if min_similarity is not None:
            hits = [hit for hit in hits if hit[3] >= min_similarity]
        hits, ranking = rank_hits(hits, query, ranker or settings.retrieval_ranker, settings.cross_encoder_model)
        return query_vectors, hits[:top_k], ranking
