import math
import re
from collections import Counter

from sqlalchemy import select, update
from sqlalchemy.orm import Session, defer

from app.models.document import Document
from app.models.document_index import DocumentChunk, DocumentIndex
from app.models.document_version import DocumentVersion


class IndexingRepository:
    """Persist document index generations and query their chunk vectors."""

    def __init__(self, db: Session):
        self.db = db

    def get_generation(self, version_id: int, fingerprint: str) -> DocumentIndex | None:
        """Find an index generation for one immutable version and configuration."""
        return self.db.scalar(select(DocumentIndex).where(
            DocumentIndex.document_version_id == version_id,
            DocumentIndex.config_fingerprint == fingerprint,
        ))

    def create_generation(self, generation: DocumentIndex) -> DocumentIndex:
        """Add and flush a generation so its identifier is available for processing."""
        self.db.add(generation)
        self.db.flush()
        return generation

    def save_chunks(self, generation: DocumentIndex, chunks: list[DocumentChunk], dimensions: int) -> None:
        """Attach chunk/vector rows and record their count and embedding dimension."""
        generation.chunks.extend(chunks)
        generation.dimensions = dimensions
        generation.chunk_count = len(chunks)

    def activate(self, generation: DocumentIndex) -> None:
        """Mark the generation active and supersede older active document indexes."""
        self.db.execute(update(DocumentIndex).where(
            DocumentIndex.document_id == generation.document_id,
            DocumentIndex.id != generation.id,
            DocumentIndex.is_active.is_(True),
        ).values(is_active=False, status="SUPERSEDED"))
        generation.is_active = True
        generation.status = "COMPLETED"

    def get_latest_status(self, document_id: int) -> DocumentIndex | None:
        """Return the most recently created indexing generation for a document."""
        return self.db.scalar(select(DocumentIndex).where(
            DocumentIndex.document_id == document_id,
        ).order_by(DocumentIndex.created_at.desc(), DocumentIndex.id.desc()).limit(1))

    def delete_document_indexes(self, document_id: int) -> int:
        """Delete every generation and its ORM-cascaded chunks for a document."""
        indexes = self.db.scalars(select(DocumentIndex).where(DocumentIndex.document_id == document_id)).all()
        count = len(indexes)
        for item in indexes:
            self.db.delete(item)
        return count

    def search(
        self,
        vector: list[float],
        top_k: int,
        provider_name: str,
        model_name: str,
        model_revision: str | None,
        document_id: int | None = None,
        category: str | None = None,
    ) -> list[tuple[DocumentChunk, DocumentIndex, Document, float]]:
        """Return cosine-ranked chunks for the active generation and configured model."""
        statement = (
            select(DocumentChunk, DocumentIndex, Document)
            .join(DocumentIndex, DocumentChunk.document_index_id == DocumentIndex.id)
            .join(Document, DocumentIndex.document_id == Document.id)
            .join(DocumentVersion, DocumentIndex.document_version_id == DocumentVersion.id)
            .where(
                DocumentIndex.status == "COMPLETED",
                DocumentIndex.is_active.is_(True),
                DocumentIndex.provider_name == provider_name,
                DocumentIndex.model_name == model_name,
                DocumentIndex.model_revision == model_revision,
                DocumentIndex.dimensions == len(vector),
                DocumentVersion.version_number == Document.current_version,
                Document.status != "DELETED",
            )
        )
        if document_id is not None:
            statement = statement.where(Document.id == document_id)
        if category is not None:
            statement = statement.where(Document.category == category)

        if self.db.bind and self.db.bind.dialect.name == "postgresql":
            distance = DocumentChunk.embedding.cosine_distance(vector)
            rows = self.db.execute(statement.add_columns(distance.label("distance")).order_by(distance).limit(top_k)).all()
            return [(chunk, index, document, 1.0 - float(distance)) for chunk, index, document, distance in rows]

        scored = []
        for chunk, index, document in self.db.execute(statement).all():
            stored_vector = chunk.embedding
            if isinstance(stored_vector, str):
                stored_vector = [float(value) for value in stored_vector.strip("[]").split(",") if value]
            similarity = self._cosine_similarity(vector, stored_vector)
            scored.append((chunk, index, document, similarity))
        return sorted(scored, key=lambda item: item[3], reverse=True)[:top_k]

    def search_lexical(
        self, query: str, top_k: int, document_id: int | None = None, category: str | None = None,
    ) -> list[tuple[DocumentChunk, DocumentIndex, Document, float]]:
        """Run full-corpus Okapi BM25 over every active current-version chunk."""
        statement = (
            select(DocumentChunk, DocumentIndex, Document)
            .options(defer(DocumentChunk.embedding))
            .join(DocumentIndex, DocumentChunk.document_index_id == DocumentIndex.id)
            .join(Document, DocumentIndex.document_id == Document.id)
            .join(DocumentVersion, DocumentIndex.document_version_id == DocumentVersion.id)
            .where(
                DocumentIndex.status == "COMPLETED", DocumentIndex.is_active.is_(True),
                DocumentVersion.version_number == Document.current_version, Document.status != "DELETED",
            )
        )
        if document_id is not None:
            statement = statement.where(Document.id == document_id)
        if category is not None:
            statement = statement.where(Document.category == category)

        rows = self.db.execute(statement).all()
        texts = [row[0].text for row in rows]
        scores = self._bm25_scores(query, texts)
        ranked = sorted(zip(rows, scores), key=lambda item: item[1], reverse=True)
        return [(chunk, index, document, float(score)) for (chunk, index, document), score in ranked[:top_k] if score > 0]

    @staticmethod
    def _bm25_scores(query: str, documents: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
        """Score documents with Okapi BM25 using corpus-wide document frequencies."""
        tokens = lambda text: re.findall(r"[\w-]+", text.lower(), re.UNICODE)
        query_terms = tokens(query)
        document_terms = [tokens(document) for document in documents]
        if not query_terms or not document_terms:
            return [0.0] * len(documents)
        lengths = [len(items) for items in document_terms]
        average_length = sum(lengths) / len(lengths) or 1.0
        frequencies = [Counter(items) for items in document_terms]
        document_frequency = Counter(term for term in set(query_terms) for doc in frequencies if doc[term])
        scores = []
        for counts, length in zip(frequencies, lengths):
            score = 0.0
            for term in query_terms:
                df = document_frequency[term]
                inverse_frequency = math.log(1 + (len(documents) - df + 0.5) / (df + 0.5))
                frequency = counts[term]
                score += inverse_frequency * frequency * (k1 + 1) / (frequency + k1 * (1 - b + b * length / average_length))
            scores.append(score)
        return scores

    @staticmethod
    def _cosine_similarity(left: list[float], right: list[float]) -> float:
        if len(left) != len(right) or not left:
            return -1.0
        dot = sum(a * b for a, b in zip(left, right))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if left_norm == 0 or right_norm == 0:
            return -1.0
        return dot / (left_norm * right_norm)
