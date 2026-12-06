from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str = "sqlite:///./enterprise_rag.db"
    storage_root: Path = Path("./storage")
    max_upload_size: int = 50 * 1024 * 1024
    supported_extensions: str = ".pdf,.docx,.txt,.md,.html,.csv,.json,.xlsx,.xls,.java,.py,.js,.sql"
    duplicate_policy: str = "reject"
    embedding_provider: str = "ollama"
    embedding_model: str = "embeddinggemma"
    embedding_base_url: str = "http://localhost:11434"
    embedding_timeout_seconds: float = 120.0
    embedding_batch_size: int = 32
    embedding_keep_alive: str = "5m"
    chat_provider: str = "ollama"
    chat_model: str = "llama3.1:8b"
    chat_timeout_seconds: float = 180.0
    chat_num_ctx: int = 4096
    chat_min_similarity: float = 0.2
    search_type: str = "dense"
    search_reranker: str = "none"
    reranker_candidate_multiplier: int = 5
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    seed_sample_data: bool = True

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
