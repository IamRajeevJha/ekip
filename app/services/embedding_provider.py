"""Embedding provider abstractions and local Ollama implementation."""

from abc import ABC, abstractmethod
import math

import httpx

from app.core.config import settings


class EmbeddingProviderError(RuntimeError):
    """Raised when an embedding provider is unavailable or returns invalid data."""


class EmbeddingProvider(ABC):
    """Provider contract shared by indexing and query embedding workflows."""

    provider_name: str
    model_name: str

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one finite, non-empty embedding vector for each input text."""


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Generate embeddings through Ollama's local `/api/embed` endpoint."""

    provider_name = "ollama"

    def __init__(
        self,
        base_url: str | None = None,
        model_name: str | None = None,
        timeout: float | None = None,
        batch_size: int | None = None,
        keep_alive: str | None = None,
    ):
        self.base_url = (base_url or settings.embedding_base_url).rstrip("/")
        self.model_name = model_name or settings.embedding_model
        self.timeout = timeout or settings.embedding_timeout_seconds
        self.batch_size = batch_size or settings.embedding_batch_size
        self.keep_alive = keep_alive or settings.embedding_keep_alive
        if self.batch_size < 1:
            raise ValueError("embedding batch size must be positive")

    @property
    def model_revision(self) -> str | None:
        """Return Ollama's installed model digest when available for safe reindexing."""
        try:
            response = httpx.get(f"{self.base_url}/api/tags", timeout=min(self.timeout, 10.0))
            response.raise_for_status()
            models = response.json().get("models", [])
            for model in models:
                name = model.get("name", "")
                if name == self.model_name or name.startswith(f"{self.model_name}:"):
                    return model.get("digest")
        except (httpx.HTTPError, ValueError, AttributeError):
            return None
        return None

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed input texts in configured batches and validate the returned vectors."""
        if not texts:
            return []
        vectors: list[list[float]] = []
        try:
            with httpx.Client(timeout=self.timeout) as client:
                for start in range(0, len(texts), self.batch_size):
                    batch = texts[start:start + self.batch_size]
                    response = client.post(
                        f"{self.base_url}/api/embed",
                        json={"model": self.model_name, "input": batch, "keep_alive": self.keep_alive},
                    )
                    response.raise_for_status()
                    payload = response.json()
                    batch_vectors = payload.get("embeddings")
                    if not isinstance(batch_vectors, list) or len(batch_vectors) != len(batch):
                        raise EmbeddingProviderError("Ollama returned an unexpected number of embeddings")
                    vectors.extend(batch_vectors)
        except EmbeddingProviderError:
            raise
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise EmbeddingProviderError(
                f"Could not generate embeddings with Ollama model '{self.model_name}' at {self.base_url}: {exc}"
            ) from exc

        dimensions: int | None = None
        validated: list[list[float]] = []
        for vector in vectors:
            if not isinstance(vector, list) or not vector:
                raise EmbeddingProviderError("Embedding provider returned an empty or invalid vector")
            values = [float(value) for value in vector]
            if dimensions is None:
                dimensions = len(values)
            if len(values) != dimensions:
                raise EmbeddingProviderError("Embedding provider returned inconsistent vector dimensions")
            if not all(math.isfinite(value) for value in values):
                raise EmbeddingProviderError("Embedding provider returned a non-finite vector value")
            validated.append(values)
        return validated
