import pytest

from app.services.chunking_service import ChunkingService
from app.services.chunking_strategies import ChunkingOptions, ChunkingStrategy
from app.schemas.chunking import ChunkingRequest


def test_auto_selects_markdown_and_keeps_heading_context(client):
    response = client.post("/api/v1/chunking/preview", json={
        "text": "# Intro\n\nFirst paragraph.\n\n## Details\n\nMore details here.",
        "file_name": "guide.md",
        "chunk_size": 80,
        "chunk_overlap": 10,
    })
    assert response.status_code == 200
    body = response.json()
    assert body["selected_strategy"] == "markdown"
    assert body["chunk_count"] == 2
    assert body["chunks"][0]["metadata"]["heading"] == "# Intro"
    assert "## Details" in body["chunks"][1]["text"]


@pytest.mark.parametrize("strategy", ["fixed_size", "token", "sentence", "paragraph", "recursive", "markdown", "code", "semantic"])
def test_all_explicit_strategies_return_chunks(client, strategy):
    response = client.post("/api/v1/chunking/preview", json={
        "text": "def alpha():\n    return 'alpha'\n\nThis is a sentence. Another related sentence.\n\nA second paragraph.",
        "file_name": "sample.py",
        "strategy": strategy,
        "chunk_size": 40,
        "chunk_overlap": 5,
    })
    assert response.status_code == 200, response.text
    assert response.json()["selected_strategy"] == strategy
    assert response.json()["chunk_count"] >= 1
    assert all(chunk["text"].strip() for chunk in response.json()["chunks"])


def test_document_metadata_can_configure_strategy_and_sizes_at_runtime(client):
    response = client.post("/api/v1/chunking/preview", json={
        "text": "one two three four five six",
        "file_name": "notes.txt",
        "document_metadata": {"chunking": {"strategy": "token", "chunk_size": 3, "chunk_overlap": 1}},
    })
    assert response.status_code == 200
    assert response.json()["selected_strategy"] == "token"
    assert response.json()["chunk_count"] == 3
    assert response.json()["chunks"][0]["metadata"]["unit"] == "words"


def test_invalid_overlap_and_strategy_return_validation_error(client):
    overlap = client.post("/api/v1/chunking/preview", json={
        "text": "text", "strategy": "fixed_size", "chunk_size": 10, "chunk_overlap": 10,
    })
    strategy = client.post("/api/v1/chunking/preview", json={
        "text": "text", "document_metadata": {"chunking": {"strategy": "unsupported"}},
    })
    assert overlap.status_code == 422
    assert strategy.status_code == 422


def test_strategy_catalog_is_exposed_in_swagger(client):
    response = client.get("/api/v1/chunking/strategies")
    assert response.status_code == 200
    assert "semantic" in response.json()["strategies"]
    schema = client.get("/openapi.json").json()
    assert "/api/v1/chunking/preview" in schema["paths"]


def test_new_strategy_can_be_registered_without_changing_service_dispatch():
    class PrefixStrategy(ChunkingStrategy):
        name = "prefix_test"

        def split(self, text, options: ChunkingOptions):
            return [(text[:options.size], {"custom": True})]

    service = ChunkingService()
    service.register_strategy(PrefixStrategy())
    name, chunks = service.chunk(ChunkingRequest(text="custom content", strategy="prefix_test"))
    assert name == "prefix_test"
    assert chunks[0].metadata == {"custom": True}
