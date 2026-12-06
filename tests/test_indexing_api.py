import hashlib
import math

from app.api.v1.indexing import get_embedding_provider
from app.services.embedding_provider import EmbeddingProvider, EmbeddingProviderError


class FakeEmbeddingProvider(EmbeddingProvider):
    provider_name = "fake"
    model_name = "test-model-v1"

    def __init__(self, model_name="test-model-v1", model_revision=None):
        self.calls = 0
        self.model_name = model_name
        self.model_revision = model_revision

    def embed(self, texts):
        self.calls += 1
        vectors = []
        for text in texts:
            vector = [0.0] * 64
            for word in text.lower().split():
                index = int.from_bytes(hashlib.sha256(word.strip(".,!?;:").encode()).digest()[:2], "big") % len(vector)
                vector[index] += 1
            norm = math.sqrt(sum(value * value for value in vector)) or 1
            vectors.append([value / norm for value in vector])
        return vectors


def configure_provider(monkeypatch, provider):
    monkeypatch.setitem(__import__("app.main", fromlist=["app"]).app.dependency_overrides, get_embedding_provider, lambda: provider)


def upload_text(client, name, content, category="docs"):
    response = client.post(
        "/api/v1/documents",
        files={"file": (name, content.encode(), "text/plain")},
        data={"category": category},
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def test_index_search_and_repeat_are_idempotent(client, monkeypatch):
    provider = FakeEmbeddingProvider()
    configure_provider(monkeypatch, provider)
    document_id = upload_text(client, "invoice.txt", "Invoice payment is due within thirty days. The supplier must include a valid invoice.")

    first = client.post(f"/api/v1/indexing/documents/{document_id}")
    assert first.status_code == 200, first.text
    assert first.json()["status"] == "COMPLETED"
    assert first.json()["is_active"] is True
    assert first.json()["dimensions"] == 64
    assert first.json()["chunk_count"] == 1
    assert provider.calls == 1

    repeated = client.post(f"/api/v1/indexing/documents/{document_id}")
    assert repeated.status_code == 200
    assert repeated.json()["index_id"] == first.json()["index_id"]
    assert provider.calls == 1

    search = client.post("/api/v1/indexing/search", json={"query": "invoice payment due", "top_k": 3})
    assert search.status_code == 200, search.text
    assert search.json()["result_count"] == 1
    assert search.json()["results"][0]["document_id"] == document_id
    assert "Invoice payment" in search.json()["results"][0]["text"]
    assert search.json()["results"][0]["embedding_model"] == "test-model-v1"


def test_bm25_is_full_text_search_and_does_not_embed_query(client, monkeypatch):
    provider = FakeEmbeddingProvider()
    configure_provider(monkeypatch, provider)
    document_id = upload_text(client, "policy.txt", "Expense reimbursement requires manager approval within ten business days.")
    assert client.post(f"/api/v1/indexing/documents/{document_id}").status_code == 200
    calls_after_indexing = provider.calls

    response = client.post("/api/v1/indexing/search", json={
        "query": "manager approval reimbursement", "search_type": "bm25", "top_k": 3,
    })
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["ranking"]["search_type"] == "bm25"
    assert body["ranking"]["bm25_candidate_count"] == 1
    assert body["model"] is None
    assert body["results"][0]["document_id"] == document_id
    assert body["results"][0]["similarity"] is None
    assert body["results"][0]["score_type"] == "bm25"
    assert provider.calls == calls_after_indexing


def test_hybrid_search_fuses_independent_dense_and_bm25_candidates(client, monkeypatch):
    provider = FakeEmbeddingProvider()
    configure_provider(monkeypatch, provider)
    document_id = upload_text(client, "faq.txt", "Password resets require identity verification with the support desk.")
    assert client.post(f"/api/v1/indexing/documents/{document_id}").status_code == 200

    response = client.post("/api/v1/indexing/search", json={
        "query": "identity verification password reset", "search_type": "hybrid", "top_k": 3,
    })
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["ranking"]["search_type"] == "hybrid"
    assert body["ranking"]["dense_candidate_count"] == 1
    assert body["ranking"]["bm25_candidate_count"] == 1
    assert body["results"][0]["document_id"] == document_id
    assert body["results"][0]["score_type"] == "rrf"


def test_index_uses_document_chunk_settings_and_request_overrides(client, monkeypatch):
    configure_provider(monkeypatch, FakeEmbeddingProvider())
    document_id = upload_text(client, "guide.txt", "Alpha topic has useful context. Beta topic explains a separate subject.")
    client.patch(f"/api/v1/documents/{document_id}", json={
        "custom_metadata": {"chunking": {"strategy": "sentence", "chunk_size": 50, "chunk_overlap": 5}}
    })
    indexed = client.post(f"/api/v1/indexing/documents/{document_id}")
    assert indexed.status_code == 200, indexed.text
    assert indexed.json()["chunking_config"]["strategy"] == "sentence"
    assert indexed.json()["chunk_count"] == 2

    overridden = client.post(f"/api/v1/indexing/documents/{document_id}", json={
        "strategy": "fixed_size", "chunk_size": 20, "chunk_overlap": 0
    })
    assert overridden.status_code == 200, overridden.text
    assert overridden.json()["chunking_config"]["strategy"] == "fixed_size"
    assert overridden.json()["is_active"] is True
    assert overridden.json()["index_id"] != indexed.json()["index_id"]


def test_version_change_supersedes_old_index_and_delete_cleans_up(client, monkeypatch):
    configure_provider(monkeypatch, FakeEmbeddingProvider())
    document_id = upload_text(client, "policy.txt", "Retention records must be kept for seven years.")
    old_index = client.post(f"/api/v1/indexing/documents/{document_id}").json()
    changed = client.post(
        f"/api/v1/documents/{document_id}/versions",
        files={"file": ("policy.txt", b"Invoices are paid within thirty days.", "text/plain")},
    )
    assert changed.status_code == 201
    old_status = client.get(f"/api/v1/indexing/documents/{document_id}/status").json()
    assert old_status["status"] == "SUPERSEDED"
    assert old_status["is_active"] is False
    new_version_id = client.get(f"/api/v1/documents/{document_id}/versions").json()[-1]["id"]
    assert old_index["document_version_id"] != new_version_id

    new_index = client.post(f"/api/v1/indexing/documents/{document_id}")
    assert new_index.status_code == 200
    assert new_index.json()["document_version_id"] == new_version_id
    current_search = client.post("/api/v1/indexing/search", json={"query": "invoices paid thirty days"})
    assert current_search.status_code == 200
    assert current_search.json()["result_count"] == 1
    assert current_search.json()["results"][0]["document_version_id"] == new_version_id
    assert "Invoices are paid" in current_search.json()["results"][0]["text"]

    deleted = client.delete(f"/api/v1/indexing/documents/{document_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted_generations"] == 2
    assert client.get(f"/api/v1/indexing/documents/{document_id}/status").status_code == 404


def test_failed_embedding_is_recorded_and_returned_in_status(client, monkeypatch):
    class BrokenProvider(FakeEmbeddingProvider):
        def __init__(self):
            super().__init__(model_name="broken-model")

        def embed(self, texts):
            raise EmbeddingProviderError("local model is not running")

    configure_provider(monkeypatch, BrokenProvider())
    document_id = upload_text(client, "notice.txt", "This document has searchable text.")
    response = client.post(f"/api/v1/indexing/documents/{document_id}")
    assert response.status_code == 502
    status = client.get(f"/api/v1/indexing/documents/{document_id}/status")
    assert status.status_code == 200
    assert status.json()["status"] == "FAILED"
    assert "not running" in status.json()["error_message"]


def test_model_switch_creates_separate_generation_and_search_uses_only_configured_model(client, monkeypatch):
    first_provider = FakeEmbeddingProvider(model_name="local-model-a", model_revision="digest-a")
    configure_provider(monkeypatch, first_provider)
    document_id = upload_text(client, "guide.txt", "A local model creates document vectors for semantic search.")
    first = client.post(f"/api/v1/indexing/documents/{document_id}").json()
    assert first["model"] == "local-model-a"
    assert first["model_revision"] == "digest-a"

    second_provider = FakeEmbeddingProvider(model_name="local-model-b", model_revision="digest-b")
    configure_provider(monkeypatch, second_provider)
    before_reindex = client.post("/api/v1/indexing/search", json={"query": "document vectors semantic search"})
    assert before_reindex.status_code == 200
    assert before_reindex.json()["result_count"] == 0

    second_response = client.post(f"/api/v1/indexing/documents/{document_id}")
    assert second_response.status_code == 200, second_response.text
    second = second_response.json()
    assert second["index_id"] != first["index_id"]
    assert second["model"] == "local-model-b"
    assert second["model_revision"] == "digest-b"
    after_reindex = client.post("/api/v1/indexing/search", json={"query": "document vectors semantic search"})
    assert after_reindex.status_code == 200
    assert after_reindex.json()["results"][0]["document_id"] == document_id


def test_document_deletion_cleans_up_chunk_vectors(client, monkeypatch):
    configure_provider(monkeypatch, FakeEmbeddingProvider())
    document_id = upload_text(client, "cleanup.txt", "Temporary document content for indexing cleanup.")
    indexed = client.post(f"/api/v1/indexing/documents/{document_id}")
    assert indexed.status_code == 200

    deleted = client.delete(f"/api/v1/documents/{document_id}")
    assert deleted.status_code == 204
    assert client.get(f"/api/v1/indexing/documents/{document_id}/status").status_code == 404
    search = client.post("/api/v1/indexing/search", json={"query": "temporary document content"})
    assert search.status_code == 200
    assert search.json()["result_count"] == 0
