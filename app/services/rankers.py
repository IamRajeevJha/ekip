"""Composable ranking strategies for already retrieved document chunks."""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache
from typing import Any


RANKERS = ("cosine", "bm25", "hybrid_rrf", "cross_encoder")
_TOKEN_RE = re.compile(r"[\w-]+", re.UNICODE)


class RankerError(RuntimeError):
    """Raised when a requested ranking strategy cannot be loaded or run."""


def rank_hits(hits: list[tuple[Any, Any, Any, float]], query: str, ranker: str, model_name: str) -> tuple[list[tuple[Any, Any, Any, float]], dict]:
    """Rerank cosine-retrieved candidates while preserving their cosine scores."""
    ranker = ranker.lower()
    if ranker not in RANKERS:
        raise RankerError(f"Unsupported ranker '{ranker}'. Choose from: {', '.join(RANKERS)}")
    if ranker == "cosine" or len(hits) < 2:
        return hits, {"ranker": ranker, "candidate_count": len(hits), "scores": [round(float(hit[3]), 5) for hit in hits]}

    if ranker == "bm25":
        scores = _bm25_scores(query, [hit[0].text for hit in hits])
        ordered = sorted(zip(hits, scores), key=lambda pair: (pair[1], pair[0][3]), reverse=True)
        return [hit for hit, _ in ordered], {"ranker": ranker, "candidate_count": len(hits), "scores": [round(score, 5) for _, score in ordered]}

    if ranker == "hybrid_rrf":
        lexical = _bm25_scores(query, [hit[0].text for hit in hits])
        dense_order = sorted(range(len(hits)), key=lambda i: hits[i][3], reverse=True)
        lexical_order = sorted(range(len(hits)), key=lambda i: lexical[i], reverse=True)
        dense_ranks = {index: rank for rank, index in enumerate(dense_order, 1)}
        lexical_ranks = {index: rank for rank, index in enumerate(lexical_order, 1)}
        scores = {index: 1 / (60 + dense_ranks[index]) + 1 / (60 + lexical_ranks[index]) for index in range(len(hits))}
        ordered = sorted(range(len(hits)), key=lambda i: scores[i], reverse=True)
        return [hits[index] for index in ordered], {"ranker": ranker, "candidate_count": len(hits), "scores": [round(scores[index], 7) for index in ordered]}

    try:
        model = _load_cross_encoder(model_name)
        scores = model.predict([(query, hit[0].text) for hit in hits], show_progress_bar=False)
    except ImportError as exc:
        raise RankerError("cross_encoder requires the optional dependencies in requirements-ranker.txt") from exc
    except Exception as exc:
        raise RankerError(f"Could not run cross-encoder '{model_name}': {exc}") from exc
    ordered = sorted(zip(hits, scores), key=lambda pair: float(pair[1]), reverse=True)
    return [hit for hit, _ in ordered], {
        "ranker": ranker, "model": model_name, "candidate_count": len(hits),
        "scores": [round(float(score), 5) for _, score in ordered],
    }


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str):
    """Load a configured local sentence-transformers model on first use."""
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model_name, local_files_only=True)


def _bm25_scores(query: str, documents: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Calculate Okapi BM25 scores over the current retrieved candidate set."""
    query_terms = _TOKEN_RE.findall(query.lower())
    tokens = [_TOKEN_RE.findall(document.lower()) for document in documents]
    if not query_terms or not tokens:
        return [0.0] * len(documents)
    lengths = [len(document) for document in tokens]
    average_length = sum(lengths) / len(lengths) or 1.0
    term_frequency = [Counter(document) for document in tokens]
    scores = []
    for frequencies, length in zip(term_frequency, lengths):
        score = 0.0
        for term in query_terms:
            df = sum(term in document for document in term_frequency)
            inverse_frequency = math.log(1 + (len(documents) - df + 0.5) / (df + 0.5))
            count = frequencies[term]
            score += inverse_frequency * count * (k1 + 1) / (count + k1 * (1 - b + b * length / average_length))
        scores.append(score)
    return scores
