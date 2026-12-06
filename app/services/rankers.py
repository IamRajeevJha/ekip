"""Optional model-based rerankers for candidates returned by a search strategy."""

from functools import lru_cache


class RankerError(RuntimeError):
    """Raised when a requested reranker cannot be loaded or run."""


def rerank_cross_encoder(hits: list, query: str, model_name: str) -> tuple[list, list[float]]:
    """Score query/chunk pairs with the configured locally cached cross-encoder."""
    try:
        model = _load_cross_encoder(model_name)
        scores = model.predict([(query, hit.chunk.text) for hit in hits], show_progress_bar=False)
    except ImportError as exc:
        raise RankerError("cross_encoder requires the optional dependencies in requirements-ranker.txt") from exc
    except Exception as exc:
        raise RankerError(f"Could not run cross-encoder '{model_name}': {exc}") from exc
    ranked = sorted(zip(hits, (float(score) for score in scores)), key=lambda pair: pair[1], reverse=True)
    for hit, score in ranked:
        hit.score = score
        hit.score_type = "cross_encoder"
    return [hit for hit, _ in ranked], [score for _, score in ranked]


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str):
    """Load a configured local sentence-transformers model on first use."""
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model_name, local_files_only=True)
