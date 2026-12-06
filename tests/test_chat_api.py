import hashlib
import json
import math

from app.api.v1.chat import get_chat_provider
from app.api.v1.indexing import get_embedding_provider
from app.services.embedding_provider import EmbeddingProvider


class FakeEmbeddingProvider(EmbeddingProvider):
    provider_name = "fake"
    model_name = "fake-embed-v1"
    model_revision = "fake-digest"

    def embed(self, texts):
        vectors = []
        for text in texts:
            vector = [0.0] * 64
            for word in text.lower().split():
                slot = int.from_bytes(hashlib.sha256(word.strip(".,!?;:").encode()).digest()[:2], "big") % 64
                vector[slot] += 1
            norm = math.sqrt(sum(value * value for value in vector)) or 1
            vectors.append([value / norm for value in vector])
        return vectors


class FakeChatProvider:
    provider_name = "fake-chat"
    model_name = "fake-chat-v1"
    model_revision = "chat-digest"

    def __init__(self):
        self.calls = []

    def generate(self, messages, format=None):
        self.calls.append((messages, format))
        if format == "json":
            text = json.dumps({"questions": ["What is the storage root?", "How are chunks indexed?"]})
        else:
            text = "The storage root is configured with STORAGE_ROOT. [S1]"
        return {"text": text, "prompt_tokens": 43, "completion_tokens": 12}


def install_providers(client, monkeypatch):
    import app.main as main_module
    embeddings, chat = FakeEmbeddingProvider(), FakeChatProvider()
    main_module.app.dependency_overrides[get_embedding_provider] = lambda: embeddings
    main_module.app.dependency_overrides[get_chat_provider] = lambda: chat
    return embeddings, chat


def test_grounded_question_returns_citation_token_usage_and_metrics(client, monkeypatch):
    _, chat = install_providers(client, monkeypatch)
    uploaded = client.post("/api/v1/documents", files={
        "file": ("guide.txt", b"The application storage root is configured with STORAGE_ROOT. Documents are indexed into chunks.", "text/plain")
    })
    assert uploaded.status_code == 201
    document_id = uploaded.json()["id"]
    indexed = client.post(f"/api/v1/indexing/documents/{document_id}")
    assert indexed.status_code == 200

    response = client.post("/api/v1/chat/ask", json={"question": "Where is storage root configured?"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert "STORAGE_ROOT" in body["answer"]
    assert body["sources"][0]["citation"] == "S1"
    assert body["sources"][0]["document_id"] == document_id
    assert body["usage"] == {"prompt_tokens": 43, "completion_tokens": 12, "total_tokens": 55}
    assert body["conversation_id"]
    assert [step["step"] for step in body["trace"]] == ["query_embedding", "vector_match", "context_assembly", "chat_generation"]
    assert body["trace"][0]["dimensions"] == 64
    assert body["trace"][1]["matched_count"] == 1
    assert "untrusted data" in chat.calls[0][0][0]["content"]

    history = client.get(f"/api/v1/chat/conversations/{body['conversation_id']}")
    assert len(history.json()["items"]) == 1
    metrics = client.get("/api/v1/chat/metrics").json()
    assert metrics["questions"] == 1
    assert metrics["prompt_tokens"] == 43
    assert metrics["completion_tokens"] == 12
    assert metrics["total_tokens"] == 55
    assert metrics["by_model"][0]["model"] == "fake-chat-v1"


def test_suggested_questions_are_grounded_and_counted(client, monkeypatch):
    _, chat = install_providers(client, monkeypatch)
    uploaded = client.post("/api/v1/documents", files={"file": ("guide.txt", b"The application uses pgvector for vector search.", "text/plain")})
    client.post(f"/api/v1/indexing/documents/{uploaded.json()['id']}")

    response = client.get("/api/v1/chat/suggestions?count=2")
    assert response.status_code == 200, response.text
    assert len(response.json()["suggestions"]) == 2
    assert response.json()["usage"]["total_tokens"] == 55
    metrics = client.get("/api/v1/chat/metrics").json()
    assert metrics["suggestion_generations"] == 1
    assert metrics["total_tokens"] == 55
    assert chat.calls[-1][1] == "json"


def test_index_inspection_shows_chunks_embedding_preview_and_stage_timings(client, monkeypatch):
    install_providers(client, monkeypatch)
    uploaded = client.post("/api/v1/documents", files={"file": ("guide.txt", b"This document describes how vectors are generated for searching.", "text/plain")})
    document_id = uploaded.json()["id"]
    indexed = client.post(f"/api/v1/indexing/documents/{document_id}")
    assert indexed.status_code == 200
    assert indexed.json()["embedding_duration_ms"] >= 0

    inspection = client.get(f"/api/v1/indexing/documents/{document_id}/chunks")
    assert inspection.status_code == 200, inspection.text
    body = inspection.json()
    assert body["dimensions"] == 64
    assert body["chunk_count"] == len(body["chunks"]) == 1
    assert body["chunks"][0]["text"]
    assert body["chunks"][0]["embedding_dimensions"] == 64
    assert len(body["chunks"][0]["embedding_preview"]) == 8
    full_vector = client.get(f"/api/v1/indexing/documents/{document_id}/chunks/0/embedding")
    assert full_vector.status_code == 200, full_vector.text
    assert full_vector.json()["dimensions"] == 64
    assert len(full_vector.json()["vector"]) == 64


def test_similarity_floor_prevents_answering_from_weak_matches(client, monkeypatch):
    _, chat = install_providers(client, monkeypatch)
    uploaded = client.post("/api/v1/documents", files={"file": ("guide.txt", b"The application storage root is configured with STORAGE_ROOT.", "text/plain")})
    client.post(f"/api/v1/indexing/documents/{uploaded.json()['id']}")

    response = client.post("/api/v1/chat/ask", json={"question": "What is STORAGE_ROOT?", "min_similarity": 1.0})
    assert response.status_code == 200
    assert response.json()["sources"] == []
    assert response.json()["trace"][1]["matched_count"] == 0
    assert response.json()["usage"]["total_tokens"] == 0
    assert chat.calls == []


def test_bm25_chat_search_skips_query_embedding_and_reports_lexical_score(client, monkeypatch):
    _, chat = install_providers(client, monkeypatch)
    uploaded = client.post("/api/v1/documents", files={
        "file": ("runbook.txt", b"Restart the worker service after updating the deployment configuration.", "text/plain")
    })
    document_id = uploaded.json()["id"]
    assert client.post(f"/api/v1/indexing/documents/{document_id}").status_code == 200

    response = client.post("/api/v1/chat/ask", json={
        "question": "How do I restart the worker?", "search_type": "bm25",
    })
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["sources"][0]["document_id"] == document_id
    assert body["sources"][0]["similarity"] is None
    assert body["sources"][0]["score_type"] == "bm25"
    assert body["trace"][0]["status"] == "skipped"
    assert body["trace"][1]["search_type"] == "bm25"
    assert "does not embed" in body["trace"][0]["reason"]
    assert len(chat.calls) == 1


def test_no_matching_documents_returns_clear_answer_without_chat_tokens(client, monkeypatch):
    _, chat = install_providers(client, monkeypatch)
    response = client.post("/api/v1/chat/ask", json={"question": "What is the project policy?"})
    assert response.status_code == 200, response.text
    assert "couldn't find relevant content" in response.json()["answer"]
    assert response.json()["sources"] == []
    assert response.json()["usage"]["total_tokens"] == 0
    assert chat.calls == []


def test_abstaining_chat_model_uses_relevant_extractive_citation(client, monkeypatch):
    class AbstainingChat(FakeChatProvider):
        def generate(self, messages, format=None):
            return {"text": "The indexed documents do not contain enough information to answer.", "prompt_tokens": 20, "completion_tokens": 9}

    import app.main as main_module
    main_module.app.dependency_overrides[get_embedding_provider] = lambda: FakeEmbeddingProvider()
    main_module.app.dependency_overrides[get_chat_provider] = lambda: AbstainingChat()
    uploaded = client.post("/api/v1/documents", files={
        "file": ("guide.txt", b"The application storage root is configured with STORAGE_ROOT.", "text/plain")
    })
    client.post(f"/api/v1/indexing/documents/{uploaded.json()['id']}")
    response = client.post("/api/v1/chat/ask", json={"question": "What is STORAGE_ROOT used for?"})
    assert response.status_code == 200, response.text
    assert "STORAGE_ROOT" in response.json()["answer"]
    assert "[S1]" in response.json()["answer"]
