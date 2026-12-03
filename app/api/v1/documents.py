from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.core.exceptions import DocumentError
from app.core.config import settings
from app.core.database import get_db
from app.schemas.document import DocumentListResponse, DocumentResponse, DocumentUpdate
from app.services.document_service import DocumentService
from app.services.storage_service import StorageService
from app.storage.local_storage import LocalStorage

router = APIRouter(prefix="/documents", tags=["documents"])


def get_service(db: Annotated[Session, Depends(get_db)]) -> DocumentService:
    """Build the request-scoped document service and local storage adapter."""
    return DocumentService(db, StorageService(LocalStorage(settings.storage_root)))


@router.post("", response_model=DocumentResponse, status_code=201, summary="Upload a document", description="Validate and store one document. Supported file extensions and maximum size are controlled by application settings.")
async def upload_document(file: UploadFile = File(...), title: str | None = Form(None), category: str | None = Form(None), uploaded_by: str | None = Form(None), service: DocumentService = Depends(get_service)):
    """Upload one file and create its initial document version."""
    content = await file.read(settings.max_upload_size + 1)
    return DocumentResponse.from_document(service.upload(file.filename or "upload", content, title, uploaded_by, category))


@router.post("/bulk", summary="Bulk upload documents", description="Upload multiple files in one request. Each file is handled independently and the response reports per-file success or failure.")
async def bulk_upload(files: list[UploadFile] = File(...), uploaded_by: str | None = Form(None), service: DocumentService = Depends(get_service)):
    """Upload multiple files while isolating individual document failures."""
    results = []
    for file in files:
        try:
            content = await file.read(settings.max_upload_size + 1)
            document = service.upload(file.filename or "upload", content, uploaded_by=uploaded_by)
            results.append({"file_name": file.filename, "document": DocumentResponse.from_document(document).model_dump(mode="json")})
        except DocumentError as exc:
            results.append({"file_name": file.filename, "error": str(exc)})
    return {"results": results, "succeeded": sum("document" in item for item in results), "failed": sum("error" in item for item in results)}


@router.get("", response_model=DocumentListResponse, summary="List documents", description="Return a paginated document list. Optional filters include file type, lifecycle status, and category.")
def list_documents(service: DocumentService = Depends(get_service), page: int = Query(1, ge=1), page_size: int = Query(20, ge=1, le=100), file_type: str | None = None, status: str | None = None, category: str | None = None):
    """List documents using pagination and optional metadata filters."""
    items, total = service.list(page, page_size, file_type, status, category)
    return DocumentListResponse(items=[DocumentResponse.from_document(item) for item in items], total=total, page=page, page_size=page_size)


@router.get("/{document_id}", response_model=DocumentResponse, summary="Get document details")
def get_document(document_id: int, service: DocumentService = Depends(get_service)):
    """Return document metadata and version history."""
    return DocumentResponse.from_document(service.get(document_id))


@router.patch("/{document_id}", response_model=DocumentResponse, summary="Update document metadata", description="Update title, category, tags, or custom metadata. This does not upload a new file version.")
def update_document(document_id: int, update: DocumentUpdate, service: DocumentService = Depends(get_service)):
    """Apply metadata changes to a document."""
    return DocumentResponse.from_document(service.update(document_id, update.model_dump(exclude_unset=True)))


@router.delete("/{document_id}", status_code=204, summary="Delete a document", description="Delete the document record, all its versions, and the associated local files.")
def delete_document(document_id: int, service: DocumentService = Depends(get_service)):
    """Delete a document and all of its stored versions."""
    service.delete(document_id)


@router.post("/{document_id}/versions", response_model=DocumentResponse, status_code=201, summary="Upload a new document version")
async def upload_version(document_id: int, file: UploadFile = File(...), service: DocumentService = Depends(get_service)):
    """Upload a replacement file as the next document version."""
    content = await file.read(settings.max_upload_size + 1)
    return DocumentResponse.from_document(service.add_version(document_id, file.filename or "upload", content))


@router.get("/{document_id}/versions", summary="List document versions")
def list_versions(document_id: int, service: DocumentService = Depends(get_service)):
    """Return the version history for a document."""
    return DocumentResponse.from_document(service.get(document_id)).versions


@router.get("/{document_id}/download", summary="Download original document", description="Download the current version by default or select a previous version with the version query parameter.")
def download_document(document_id: int, service: DocumentService = Depends(get_service), version: int | None = None):
    """Return the requested file version as an attachment."""
    metadata, content = service.file(document_id, version)
    return Response(content=content, media_type="application/octet-stream", headers={"Content-Disposition": f'attachment; filename="{metadata.file_name}"'})
