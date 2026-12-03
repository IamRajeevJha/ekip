import json
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DocumentUpdate(BaseModel):
    title: str | None = Field(default=None, max_length=255)
    category: str | None = Field(default=None, max_length=100)
    tags: list[str] | None = None
    custom_metadata: dict[str, Any] | None = None


class DocumentVersionResponse(BaseModel):
    id: int
    version_number: int
    file_name: str
    file_type: str
    file_size: int
    checksum: str
    created_at: datetime
    model_config = ConfigDict(from_attributes=True)


class DocumentResponse(BaseModel):
    id: int
    title: str
    category: str | None
    tags: list[str]
    custom_metadata: dict[str, Any]
    uploaded_by: str | None
    status: str
    current_version: int
    created_at: datetime
    updated_at: datetime
    versions: list[DocumentVersionResponse] = []

    @classmethod
    def from_document(cls, document):
        """Convert an ORM document and its JSON metadata into the API schema."""
        return cls(
            id=document.id, title=document.title, category=document.category,
            tags=json.loads(document.tags or "[]"), custom_metadata=json.loads(document.custom_metadata or "{}"),
            uploaded_by=document.uploaded_by, status=document.status.value,
            current_version=document.current_version, created_at=document.created_at,
            updated_at=document.updated_at, versions=document.versions,
        )


class DocumentListResponse(BaseModel):
    items: list[DocumentResponse]
    total: int
    page: int
    page_size: int
