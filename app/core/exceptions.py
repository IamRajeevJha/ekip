class DocumentError(Exception):
    """Base exception for document operations."""


class DocumentNotFoundError(DocumentError):
    pass


class DuplicateDocumentError(DocumentError):
    pass


class InvalidDocumentError(DocumentError):
    pass


class StorageError(DocumentError):
    pass
