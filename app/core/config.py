from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str = "sqlite:///./enterprise_rag.db"
    storage_root: Path = Path("./storage")
    max_upload_size: int = 50 * 1024 * 1024
    supported_extensions: str = ".pdf,.docx,.txt,.md,.html,.csv,.json,.xlsx,.xls,.java,.py,.js,.sql"
    duplicate_policy: str = "reject"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @property
    def allowed_extensions(self) -> set[str]:
        """Return the configured extensions as a normalized set."""
        return {item.strip().lower() for item in self.supported_extensions.split(",") if item.strip()}


@lru_cache
def get_settings() -> Settings:
    """Return the cached application settings instance."""
    return Settings()


settings = get_settings()
