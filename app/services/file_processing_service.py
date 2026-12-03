import hashlib
import json
from pathlib import Path

from app.core.config import settings
from app.core.exceptions import InvalidDocumentError


class FileProcessingService:
    SIGNATURES = {".pdf": b"%PDF-", ".png": b"\x89PNG", ".jpg": b"\xff\xd8\xff", ".jpeg": b"\xff\xd8\xff"}

    def validate_and_checksum(self, filename: str, content: bytes) -> tuple[str, str, int]:
        """Validate configured file constraints and return extension, SHA-256, and size."""
        extension = Path(filename).suffix.lower()
        if extension not in settings.allowed_extensions:
            raise InvalidDocumentError(f"Unsupported file extension: {extension or '(none)'}")
        if not content:
            raise InvalidDocumentError("The uploaded file is empty")
        if len(content) > settings.max_upload_size:
            raise InvalidDocumentError(f"File exceeds maximum size of {settings.max_upload_size} bytes")
        signature = self.SIGNATURES.get(extension)
        if signature and not content.startswith(signature):
            raise InvalidDocumentError(f"File content does not match {extension} format")
        if extension == ".json":
            try:
                json.loads(content)
            except (ValueError, UnicodeDecodeError) as exc:
                raise InvalidDocumentError("Invalid JSON file") from exc
        return extension, hashlib.sha256(content).hexdigest(), len(content)
