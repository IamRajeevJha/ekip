from fastapi import APIRouter, HTTPException

from app.schemas.chunking import ChunkingRequest, ChunkingResponse
from app.services.chunking_service import ChunkingService

router = APIRouter(prefix="/chunking", tags=["chunking"])
service = ChunkingService()


@router.get("/strategies", summary="List chunking strategies", description="List the chunking strategies supported for an individual document request.")
def list_chunking_strategies():
    """Return the available chunking strategies and automatic selection behavior."""
    return {
        "strategies": list(service.strategy_names),
        "automatic_selection": {
            "markdown": "Markdown heading-aware chunks",
            "code": "Code block-aware chunks",
            "other": "Recursive paragraph and sentence chunks",
        },
    }


@router.post("/preview", response_model=ChunkingResponse, summary="Chunk extracted document text", description="Preview chunks for extracted text. The strategy and sizing can be overridden per request or supplied under document_metadata.chunking.")
def preview_chunks(request: ChunkingRequest):
    """Chunk document text using the explicit or document-selected strategy."""
    try:
        strategy, chunks = service.chunk(request)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ChunkingResponse(selected_strategy=strategy, chunk_count=len(chunks), chunks=chunks)
