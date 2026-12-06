from collections.abc import Generator

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings


class Base(DeclarativeBase):
    pass


connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
engine = create_engine(settings.database_url, pool_pre_ping=True, connect_args=connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    """Yield a request-scoped database session and close it afterward."""
    with SessionLocal() as session:
        yield session


def init_db() -> None:
    """Create database tables for the registered SQLAlchemy models."""
    from app.models import Document, DocumentChunk, DocumentIndex, DocumentVersion  # noqa: F401

    if engine.dialect.name == "postgresql":
        with engine.begin() as connection:
            connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(bind=engine)
    # Additive runtime migration for installations created before RAG stage
    # diagnostics were added. Keep this list limited to backward-compatible fields.
    additions = {
        "document_indices": {
            "extraction_duration_ms": "INTEGER NOT NULL DEFAULT 0",
            "chunking_duration_ms": "INTEGER NOT NULL DEFAULT 0",
            "embedding_duration_ms": "INTEGER NOT NULL DEFAULT 0",
        },
        "chat_interactions": {"trace": "JSON NOT NULL DEFAULT '[]'"},
    }
    for table_name, columns in additions.items():
        existing_tables = set(inspect(engine).get_table_names())
        if table_name not in existing_tables:
            continue
        existing_columns = {column["name"] for column in inspect(engine).get_columns(table_name)}
        for column_name, column_type in columns.items():
            if column_name not in existing_columns:
                with engine.begin() as connection:
                    connection.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type}"))
