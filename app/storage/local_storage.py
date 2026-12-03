from pathlib import Path
from uuid import uuid4

from app.core.exceptions import StorageError


class LocalStorage:
    def __init__(self, root: Path):
        """Initialize local document and temporary storage directories."""
        self.root = root
        (root / "documents").mkdir(parents=True, exist_ok=True)
        (root / "temp").mkdir(parents=True, exist_ok=True)

    def save(self, content: bytes, extension: str) -> str:
        """Write content to a generated path and return its relative key."""
        key = f"documents/{uuid4().hex}{extension}"
        path = self.root / key
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        except OSError as exc:
            raise StorageError("Unable to store document") from exc
        return key

    def read(self, key: str) -> bytes:
        """Read a stored file after checking the key stays inside the root."""
        path = (self.root / key).resolve()
        if self.root.resolve() not in path.parents:
            raise StorageError("Invalid storage key")
        try:
            return path.read_bytes()
        except OSError as exc:
            raise StorageError("Unable to retrieve document") from exc

    def delete(self, key: str) -> None:
        """Delete a stored file after checking the key stays inside the root."""
        path = (self.root / key).resolve()
        if self.root.resolve() not in path.parents:
            raise StorageError("Invalid storage key")
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            raise StorageError("Unable to delete document") from exc
