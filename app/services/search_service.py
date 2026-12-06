"""Dense, lexical, and hybrid retrieval with optional local cross-encoder reranking."""

from dataclasses import dataclass
import time
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import settings
from app.repositories.indexing_repository import IndexingRepository
from app.services.embedding_provider import EmbeddingProvider, EmbeddingProviderError
from app.services.rankers import RankerError, rerank_cross_encoder


SEARCH_TYPES = ("dense", "bm25", "hybrid")
RERANKERS = ("none", "cross_encoder")


@dataclass
class SearchHit:
    """A retrieved chunk with distinct relevance and vector-similarity scores."""
    chunk: Any
    index: Any
    document: Any
    score: float
    score_type: str
    similarity: float | None = None


class SearchService:
    """Run one of the supported retrieval modes over active indexed chunks."""

    def __init__(self, db: Session, embeddings: EmbeddingProvider):
        self.db = db
        self.embeddings = embeddings
        self.repository = IndexingRepository(db)

    def search(
        self, query: str, top_k: int, search_type: str | None = None,
        reranker: str | None = None, document_id: int | None = None,
        category: str | None = None, min_similarity: float | None = None,
        legacy_ranker: str | None = None,
    ) -> tuple[list[SearchHit], dict]:
        """Retrieve via dense, BM25, or independent hybrid search, then optionally rerank."""
        if legacy_ranker and not search_type:
            search_type = {"cosine": "dense", "bm25": "bm25", "hybrid_rrf": "hybrid", "cross_encoder": "dense"}[legacy_ranker]
            if legacy_ranker == "cross_encoder" and not reranker:
                reranker = "cross_encoder"
        search_type = (search_type or settings.search_type).lower()
        reranker = (reranker or settings.search_reranker).lower()
        if search_type not in SEARCH_TYPES:
            raise RankerError(f"Unsupported search type '{search_type}'. Choose from: {', '.join(SEARCH_TYPES)}")
        if reranker not in RERANKERS:
            raise RankerError(f"Unsupported reranker '{reranker}'. Choose from: {', '.join(RERANKERS)}")

        candidate_count = min(top_k * max(1, settings.reranker_candidate_multiplier), 1000)
        dense_hits: list[tuple] = []
        lexical_hits: list[tuple] = []
        query_vector = None
        embedding_duration_ms = 0
        if search_type in {"dense", "hybrid"}:
            embedding_started = time.perf_counter()
            vectors = self.embeddings.embed([query])
            if len(vectors) != 1:
                raise EmbeddingProviderError("Embedding provider did not return one vector for the query")
            query_vector = vectors[0]
            embedding_duration_ms = round((time.perf_counter() - embedding_started) * 1000)
            dense_hits = self.repository.search(
                query_vector, candidate_count, self.embeddings.provider_name, self.embeddings.model_name,
                getattr(self.embeddings, "model_revision", None), document_id, category,
            )
        if search_type in {"bm25", "hybrid"}:
            lexical_hits = self.repository.search_lexical(query, candidate_count, document_id, category)

        if search_type == "dense":
            hits = [SearchHit(chunk, index, doc, float(score), "cosine", float(score)) for chunk, index, doc, score in dense_hits]
            if min_similarity is not None:
                hits = [hit for hit in hits if hit.similarity is not None and hit.similarity >= min_similarity]
        elif search_type == "bm25":
            hits = [SearchHit(chunk, index, doc, float(score), "bm25") for chunk, index, doc, score in lexical_hits]
        else:
            hits = self._fuse(dense_hits, lexical_hits)

        if reranker == "cross_encoder" and hits:
            hits, rerank_scores = rerank_cross_encoder(hits, query, settings.cross_encoder_model)
        else:
            rerank_scores = None
        details = {
            "search_type": search_type, "reranker": reranker,
            "dense_candidate_count": len(dense_hits), "bm25_candidate_count": len(lexical_hits),
            "result_count": min(len(hits), top_k),
            "scores": [round(hit.score, 6) for hit in hits[:top_k]],
            "score_type": hits[0].score_type if hits else ("cross_encoder" if reranker == "cross_encoder" else search_type),
            "min_similarity_applied": search_type == "dense",
        }
        if query_vector is not None:
            details["query_embedding"] = {
                "provider": self.embeddings.provider_name, "model": self.embeddings.model_name,
                "dimensions": len(query_vector), "duration_ms": embedding_duration_ms,
                "vector_preview": [round(float(value), 6) for value in query_vector[:8]],
            }
        if rerank_scores is not None:
            details["reranker_model"] = settings.cross_encoder_model
            details["scores"] = [round(score, 6) for score in rerank_scores[:top_k]]
            details["score_type"] = "cross_encoder"
        return hits[:top_k], details

    @staticmethod
    def _fuse(dense_hits: list[tuple], lexical_hits: list[tuple], constant: int = 60) -> list[SearchHit]:
        """Fuse independent dense and full-corpus BM25 result lists with RRF."""
        merged: dict[int, SearchHit] = {}
        fused: dict[int, float] = {}
        for result_list, source in ((dense_hits, "dense"), (lexical_hits, "bm25")):
            for rank, (chunk, index, document, raw_score) in enumerate(result_list, 1):
                hit_id = chunk.id
                score = 1.0 / (constant + rank)
                fused[hit_id] = fused.get(hit_id, 0.0) + score
                existing = merged.get(hit_id)
                if existing is None:
                    merged[hit_id] = SearchHit(
                        chunk, index, document, score, "rrf",
                        float(raw_score) if source == "dense" else None,
                    )
                elif source == "dense":
                    existing.similarity = float(raw_score)
        for hit_id, hit in merged.items():
            hit.score = fused[hit_id]
        return sorted(merged.values(), key=lambda hit: hit.score, reverse=True)
