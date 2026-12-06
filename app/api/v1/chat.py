from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.v1.indexing import get_embedding_provider
from app.core.config import settings
from app.core.database import get_db
from app.models.chat_interaction import ChatInteraction
from app.schemas.chat import AskRequest, AskResponse, ChatHistoryResponse, ChatMetricsResponse, SuggestionsResponse
from app.services.chat_provider import ChatProviderError, OllamaChatProvider
from app.services.embedding_provider import EmbeddingProviderError
from app.services.rag_chat_service import RagChatService
from app.services.rankers import RankerError

router = APIRouter(prefix="/chat", tags=["chat"])


def get_chat_provider():
    """Build the configured local chat model provider."""
    if settings.chat_provider.lower() != "ollama":
        raise HTTPException(status_code=503, detail=f"Unsupported chat provider: {settings.chat_provider}")
    return OllamaChatProvider()


def get_chat_service(
    db: Annotated[Session, Depends(get_db)],
    embeddings=Depends(get_embedding_provider),
    chat=Depends(get_chat_provider),
) -> RagChatService:
    """Build a request scoped grounded chat service."""
    return RagChatService(db, embeddings, chat)


@router.post("/ask", response_model=AskResponse, summary="Ask a question about indexed documents", description="Search active chunks using the requested dense, BM25, or hybrid mode, optionally rerank with the local cross-encoder, assemble cited context, and generate a locally hosted answer. The response includes the query/search trace and token usage. Anonymous; no authentication is configured.")
def ask_question(request: AskRequest, service: RagChatService = Depends(get_chat_service)):
    """Answer a question from indexed content and return source citations and usage."""
    try:
        return service.ask(
            request.question, request.conversation_id, request.top_k, request.min_similarity,
            request.search_type, request.reranker, request.ranker,
        )
    except EmbeddingProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ChatProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except RankerError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/suggestions", response_model=SuggestionsResponse, summary="Suggest questions from indexed documents", description="Generate grounded question suggestions from active document indexes and include token usage.")
def suggest_questions(count: int = Query(5, ge=1, le=10), service: RagChatService = Depends(get_chat_service)):
    """Return suggested questions based on currently active indexed documents."""
    try:
        return service.suggestions(count)
    except ChatProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/conversations/{conversation_id}", response_model=ChatHistoryResponse, summary="Get chat conversation history")
def get_conversation(conversation_id: str, db: Annotated[Session, Depends(get_db)]):
    """Return persisted question and answer turns for the supplied anonymous id."""
    rows = db.scalars(select(ChatInteraction).where(
        ChatInteraction.conversation_id == conversation_id,
        ChatInteraction.interaction_type == "question",
    ).order_by(ChatInteraction.id)).all()
    return {"conversation_id": conversation_id, "items": [
        {"question": row.question, "answer": row.answer, "sources": row.sources,
         "trace": row.trace,
         "model": row.model_name, "prompt_tokens": row.prompt_tokens,
         "completion_tokens": row.completion_tokens, "duration_ms": row.duration_ms,
         "created_at": row.created_at}
        for row in rows
    ]}


@router.get("/metrics", response_model=ChatMetricsResponse, summary="Get chat and token usage metrics", description="Return question counts, status, aggregate model token usage, latency, and recent anonymous interactions for the no-auth admin UI.")
def get_chat_metrics(db: Annotated[Session, Depends(get_db)]):
    """Aggregate persisted model usage and recent interactions."""
    questions = db.scalars(select(ChatInteraction).where(ChatInteraction.interaction_type == "question")).all()
    suggestions = db.scalar(select(func.count()).select_from(ChatInteraction).where(ChatInteraction.interaction_type == "suggestion")) or 0
    interactions = db.scalars(select(ChatInteraction)).all()
    prompt = sum(row.prompt_tokens for row in interactions)
    completion = sum(row.completion_tokens for row in interactions)
    models = db.execute(select(
        ChatInteraction.model_name,
        func.count(ChatInteraction.id),
        func.sum(ChatInteraction.prompt_tokens),
        func.sum(ChatInteraction.completion_tokens),
    ).group_by(ChatInteraction.model_name)).all()
    recent_rows = db.scalars(select(ChatInteraction).order_by(ChatInteraction.id.desc()).limit(20)).all()
    return {
        "questions": len(questions),
        "successful_questions": sum(row.status == "COMPLETED" for row in questions),
        "failed_questions": sum(row.status != "COMPLETED" for row in questions),
        "suggestion_generations": suggestions,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "average_response_ms": round(sum(row.duration_ms for row in questions) / len(questions), 2) if questions else 0,
        "by_model": [{"model": name, "interactions": int(count), "prompt_tokens": int(p or 0), "completion_tokens": int(c or 0)} for name, count, p, c in models],
        "recent": [{"type": row.interaction_type, "question": row.question, "model": row.model_name,
                    "prompt_tokens": row.prompt_tokens, "completion_tokens": row.completion_tokens,
                    "duration_ms": row.duration_ms, "status": row.status, "created_at": row.created_at}
                   for row in recent_rows],
    }
