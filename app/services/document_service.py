import json
from pathlib import Path

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.exceptions import DocumentNotFoundError, DuplicateDocumentError
from app.models.document import Document, DocumentStatus
from app.models.document_version import DocumentVersion
from app.models.document_index import DocumentIndex
from app.repositories.document_repository import DocumentRepository
from app.services.file_processing_service import FileProcessingService
from app.services.storage_service import StorageService


class DocumentService:
    def __init__(self, db: Session, storage: StorageService):
        """Create a document workflow service for one database session."""
        self.repo = DocumentRepository(db)
        self.db = db
        self.storage = storage
        self.file_processor = FileProcessingService()

    def upload(self, filename: str, content: bytes, title: str | None = None, uploaded_by: str | None = None, category: str | None = None):
        """Validate, deduplicate, store, and register a new document."""
        extension, checksum, size = self.file_processor.validate_and_checksum(filename, content)
        if settings.duplicate_policy == "reject" and self.repo.find_checksum(checksum):
            raise DuplicateDocumentError("A document with identical content already exists")
        key = self.storage.save(content, extension)
        try:
            document = self.repo.create(Document(title=title or filename, uploaded_by=uploaded_by, category=category, status=DocumentStatus.UPLOADED, current_version=1))
            self.repo.add_version(DocumentVersion(document_id=document.id, version_number=1, file_name=filename, file_type=extension.lstrip("."), file_size=size, checksum=checksum, storage_key=key))
            self.db.commit()
            return self.repo.get(document.id)
        except Exception:
            self.db.rollback()
            self.storage.delete(key)
            raise

    def get(self, document_id: int):
        """Return an active document or raise when it does not exist."""
        document = self.repo.get(document_id)
        if not document or document.status == DocumentStatus.DELETED:
            raise DocumentNotFoundError("Document not found")
        return document

    def list(self, page: int, page_size: int, file_type: str | None, status: str | None, category: str | None):
        """Return a filtered page of documents and the matching total."""
        return self.repo.list(page, page_size, file_type, status, category)

    def update(self, document_id: int, values: dict):
        """Update document metadata without creating a file version."""
        document = self.get(document_id)
        for key in ("title", "category"):
            if key in values:
                setattr(document, key, values[key])
        if "tags" in values:
            document.tags = json.dumps(values["tags"])
        if "custom_metadata" in values:
            document.custom_metadata = json.dumps(values["custom_metadata"])
        self.db.commit()
        return self.get(document_id)

    def add_version(self, document_id: int, filename: str, content: bytes):
        """Validate and attach a new uploaded file version to a document."""
        document = self.get(document_id)
        extension, checksum, size = self.file_processor.validate_and_checksum(filename, content)
        if self.repo.find_checksum(checksum):
            raise DuplicateDocumentError("A document version with identical content already exists")
        key = self.storage.save(content, extension)
        number = document.current_version + 1
        try:
            self.repo.add_version(DocumentVersion(document_id=document_id, version_number=number, file_name=filename, file_type=extension.lstrip("."), file_size=size, checksum=checksum, storage_key=key))
            document.current_version = number
            document.status = DocumentStatus.UPLOADED
            self.db.execute(update(DocumentIndex).where(
                DocumentIndex.document_id == document_id,
                DocumentIndex.is_active.is_(True),
            ).values(is_active=False, status="SUPERSEDED"))
            self.db.commit()
            return self.get(document_id)
        except Exception:
            self.db.rollback()
            self.storage.delete(key)
            raise

    def delete(self, document_id: int):
        """Delete a document, its version records, and its stored files."""
        document = self.get(document_id)
        for generation in self.db.scalars(select(DocumentIndex).where(DocumentIndex.document_id == document_id)).all():
            self.db.delete(generation)
        for version in document.versions:
            self.storage.delete(version.storage_key)
        self.repo.delete(document)
        self.db.commit()

    def file(self, document_id: int, version: int | None = None):
        """Return file metadata and bytes for the requested or current version."""
        document = self.get(document_id)
        target = version or document.current_version
        item = self.repo.get_version(document_id, target)
        if not item:
            raise DocumentNotFoundError("Document version not found")
        return item, self.storage.retrieve(item.storage_key)
