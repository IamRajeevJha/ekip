from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.models.document import Document
from app.models.document_version import DocumentVersion


class DocumentRepository:
    def __init__(self, db: Session):
        """Create a repository bound to a SQLAlchemy session."""
        self.db = db

    def create(self, document: Document) -> Document:
        """Add and flush a document record."""
        self.db.add(document)
        self.db.flush()
        return document

    def add_version(self, version: DocumentVersion) -> DocumentVersion:
        """Add and flush a document version record."""
        self.db.add(version)
        self.db.flush()
        return version

    def get(self, document_id: int) -> Document | None:
        """Fetch a document with its versions, if present."""
        return self.db.scalar(select(Document).options(selectinload(Document.versions)).where(Document.id == document_id))

    def get_version(self, document_id: int, version_number: int) -> DocumentVersion | None:
        """Fetch one version belonging to a document."""
        return self.db.scalar(select(DocumentVersion).where(DocumentVersion.document_id == document_id, DocumentVersion.version_number == version_number))

    def find_checksum(self, checksum: str) -> DocumentVersion | None:
        """Find a stored version with the given content checksum."""
        return self.db.scalar(select(DocumentVersion).where(DocumentVersion.checksum == checksum))

    def list(self, page: int, page_size: int, file_type: str | None, status: str | None, category: str | None):
        """Return matching documents for a page and their total count."""
        query = select(Document).options(selectinload(Document.versions)).where(Document.status != "DELETED")
        if status:
            query = query.where(Document.status == status)
        if category:
            query = query.where(Document.category == category)
        if file_type:
            query = query.join(DocumentVersion, DocumentVersion.document_id == Document.id).where(DocumentVersion.file_type == file_type.lower().lstrip("."))
        total_query = select(func.count()).select_from(query.order_by(None).subquery())
        items = self.db.scalars(query.order_by(Document.created_at.desc()).offset((page - 1) * page_size).limit(page_size)).unique().all()
        return items, self.db.scalar(total_query) or 0

    def delete(self, document: Document) -> None:
        """Mark a document record for deletion in the current transaction."""
        self.db.delete(document)
