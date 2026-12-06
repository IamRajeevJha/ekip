import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import settings
from app.core.database import Base, get_db
import app.main as main_module
from app.main import app
from app.models import Document, DocumentVersion  # noqa: F401


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Provide an API client backed by isolated in-memory database and storage."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    testing_sessions = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        with testing_sessions() as session:
            yield session

    monkeypatch.setattr(settings, "storage_root", tmp_path / "storage")
    monkeypatch.setattr(settings, "duplicate_policy", "reject")
    monkeypatch.setattr(settings, "seed_sample_data", False)
    monkeypatch.setattr(main_module, "init_db", lambda: None)
    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()
