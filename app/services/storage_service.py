from app.storage.local_storage import LocalStorage


class StorageService:
    def __init__(self, storage: LocalStorage):
        """Create a storage facade backed by the supplied implementation."""
        self.storage = storage

    def save(self, content: bytes, extension: str) -> str:
        """Persist file content and return its storage key."""
        return self.storage.save(content, extension)

    def retrieve(self, key: str) -> bytes:
        """Read and return content identified by a storage key."""
        return self.storage.read(key)

    def delete(self, key: str) -> None:
        """Remove stored content identified by a storage key."""
        self.storage.delete(key)
