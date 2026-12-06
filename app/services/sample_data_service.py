"""Seed a fictional sample document on first startup for an immediately usable UI."""

import json
import logging
from pathlib import Path

import httpx
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import SessionLocal
from app.models.document import Document, DocumentStatus
from app.services.document_service import DocumentService
from app.services.embedding_provider import EmbeddingProviderError, OllamaEmbeddingProvider
from app.services.indexing_service import IndexingError, IndexingService
from app.services.storage_service import StorageService
from app.storage.local_storage import LocalStorage

logger = logging.getLogger(__name__)
SAMPLE_RESOURCES = Path(__file__).resolve().parents[2] / "resources"


def _embedding_model_is_available(provider: OllamaEmbeddingProvider) -> bool:
    """Check local Ollama and the configured embedding model without a long timeout."""
    try:
        response = httpx.get(f"{provider.base_url}/api/tags", timeout=2.0)
        response.raise_for_status()
        models = response.json().get("models", [])
        return any(
            model.get("name") == provider.model_name or model.get("name", "").startswith(f"{provider.model_name}:")
            for model in models
        )
    except (httpx.HTTPError, ValueError, AttributeError):
        return False


def seed_sample_data() -> None:
    """Insert and, when possible, index bundled demo content on an empty database."""
    if not settings.seed_sample_data:
        logger.info("Bundled sample document seeding is disabled")
        return
    resources = sorted(SAMPLE_RESOURCES.glob("*.md"))
    if not resources:
        logger.warning("No Markdown sample resources were found in %s", SAMPLE_RESOURCES)
        return

    with SessionLocal() as db:
        existing_documents = db.scalar(select(func.count()).select_from(Document).where(Document.status != DocumentStatus.DELETED)) or 0
        if existing_documents:
            logger.info("Skipping sample seed because %s document(s) already exist", existing_documents)
            return

        storage = StorageService(LocalStorage(settings.storage_root))
        documents = DocumentService(db, storage)
        embeddings = OllamaEmbeddingProvider()
        indexing = IndexingService(db, documents, embeddings)
        for resource in resources:
            try:
                document = documents.upload(
                    resource.name,
                    resource.read_bytes(),
                    title="Sample Employee Handbook",
                    uploaded_by="Bundled sample data",
                    category="Sample knowledge",
                )
                document.custom_metadata = json.dumps({
                    "sample_data": True,
                    "source": f"resources/{resource.name}",
                    "chunking": {"strategy": "markdown", "chunk_size": 900, "chunk_overlap": 100},
                })
                db.commit()
                logger.info("Seeded sample document %s from resources/%s", document.id, resource.name)
                if _embedding_model_is_available(embeddings):
                    try:
                        generation = indexing.index_document(document.id)
                        logger.info("Indexed sample document %s into %s chunks", document.id, generation.chunk_count)
                    except (IndexingError, EmbeddingProviderError):
                        logger.exception("Could not index the bundled sample document; use Admin to retry")
                else:
                    logger.warning("Local embedding model is unavailable; sample document is uploaded and can be indexed from Admin")
            except Exception:
                db.rollback()
                logger.exception("Could not seed sample resource %s", resource.name)
