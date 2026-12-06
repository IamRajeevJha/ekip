from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10000)
    conversation_id: str | None = Field(default=None, max_length=64)
    top_k: int = Field(default=5, ge=1, le=20)
    min_similarity: float | None = Field(default=None, ge=-1, le=1)
    search_type: str | None = Field(default=None, pattern="^(dense|bm25|hybrid)$")
    reranker: str | None = Field(default=None, pattern="^(none|cross_encoder)$")
    # Legacy compatibility for the previous ranker selector.
    ranker: str | None = Field(default=None, pattern="^(cosine|bm25|hybrid_rrf|cross_encoder)$", exclude=True)


class ChatSource(BaseModel):
    citation: str
    document_id: int
    document_title: str
    document_version: int
    chunk_id: int
    chunk_index: int
    similarity: float | None
    rank_score: float
    score_type: str
    text: str


class AskResponse(BaseModel):
    conversation_id: str
    question: str
    answer: str
    sources: list[ChatSource]
    trace: list[dict[str, Any]]
    model: str
    model_revision: str | None
    usage: dict[str, int]
    duration_ms: int


class SuggestionsResponse(BaseModel):
    suggestions: list[str]
    model: str
    usage: dict[str, int]


class ChatMetricsResponse(BaseModel):
    questions: int
    successful_questions: int
    failed_questions: int
    suggestion_generations: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    average_response_ms: float
    by_model: list[dict[str, Any]]
    recent: list[dict[str, Any]]


class ChatHistoryResponse(BaseModel):
    conversation_id: str
    items: list[dict[str, Any]]
