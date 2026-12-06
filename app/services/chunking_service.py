"""Runtime strategy selection and execution for document chunking."""

from pathlib import Path
from typing import Any

from app.schemas.chunking import ChunkingRequest, TextChunk
from app.services.chunking_strategies import (
    ChunkingOptions,
    ChunkingStrategy,
    CodeStrategy,
    FixedSizeStrategy,
    MarkdownStrategy,
    ParagraphStrategy,
    RecursiveStrategy,
    SemanticStrategy,
    SentenceStrategy,
    TokenStrategy,
)


class ChunkingService:
    """Resolve a document's configured strategy and delegate splitting to it.

    Add algorithms by implementing ``ChunkingStrategy`` and calling
    ``register_strategy``; this orchestration service does not need new branches.
    """

    CODE_EXTENSIONS = {".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".cs", ".go", ".rs", ".cpp", ".c", ".h", ".sql", ".sh"}
    DEFAULT_STRATEGIES = (
        FixedSizeStrategy(), TokenStrategy(), SentenceStrategy(), ParagraphStrategy(),
        RecursiveStrategy(), MarkdownStrategy(), CodeStrategy(), SemanticStrategy(),
    )

    def __init__(self, strategies: list[ChunkingStrategy] | None = None):
        self._strategies: dict[str, ChunkingStrategy] = {}
        for strategy in strategies or self.DEFAULT_STRATEGIES:
            self.register_strategy(strategy)

    @property
    def strategy_names(self) -> tuple[str, ...]:
        """Registered strategies, including the automatic-selection option."""
        return ("auto", *self._strategies.keys())

    def register_strategy(self, strategy: ChunkingStrategy, *, replace: bool = False) -> None:
        """Register an implementation by its stable public name."""
        if not strategy.name or strategy.name == "auto":
            raise ValueError("A strategy must have a non-empty name other than 'auto'")
        if strategy.name in self._strategies and not replace:
            raise ValueError(f"Chunking strategy already registered: {strategy.name}")
        self._strategies[strategy.name] = strategy

    def chunk(self, request: ChunkingRequest) -> tuple[str, list[TextChunk]]:
        config: dict[str, Any] = request.document_metadata.get("chunking", {})
        requested = request.strategy
        if requested == "auto" and config.get("strategy"):
            requested = config["strategy"]
        if requested != "auto" and requested not in self._strategies:
            raise ValueError(f"Unsupported chunking strategy: {requested}")

        strategy_name = self.select_strategy(requested, request.file_name, request.file_type)
        strategy = self._strategies.get(strategy_name)
        if strategy is None:
            raise ValueError(f"No strategy registered for document type: {strategy_name}")

        size = self._configured_int(request, config, "chunk_size", 1000)
        overlap = self._configured_int(request, config, "chunk_overlap", 100)
        threshold = float(config.get("semantic_threshold", request.semantic_threshold))
        if not 1 <= size <= 20000:
            raise ValueError("chunk_size must be between 1 and 20000")
        if not 0 <= overlap <= 5000:
            raise ValueError("chunk_overlap must be between 0 and 5000")
        if not 0 <= threshold <= 1:
            raise ValueError("semantic_threshold must be between 0 and 1")
        if overlap >= size and strategy_name in {"fixed_size", "token"}:
            raise ValueError("chunk_overlap must be smaller than chunk_size")

        options = ChunkingOptions(size=size, overlap=overlap, semantic_threshold=threshold)
        pieces = strategy.split(request.text, options)
        chunks: list[TextChunk] = []
        cursor = 0
        for index, (piece, metadata) in enumerate(pieces):
            start = request.text.find(piece, cursor)
            if start < 0:
                start = request.text.find(piece)
            if start < 0:
                start = cursor
            end = min(len(request.text), start + len(piece))
            chunks.append(TextChunk(index=index, text=piece, start_char=start, end_char=end, metadata=metadata))
            cursor = max(start + 1, end - overlap)
        return strategy_name, chunks

    @staticmethod
    def _configured_int(request: ChunkingRequest, config: dict[str, Any], key: str, default: int) -> int:
        if key in request.model_fields_set:
            return getattr(request, key)
        return int(config.get(key, default))

    @classmethod
    def select_strategy(cls, requested: str, file_name: str | None, file_type: str | None) -> str:
        """Select document-aware defaults; explicit strategies are returned unchanged."""
        if requested != "auto":
            return requested
        extension = Path(file_name or file_type or "").suffix.lower()
        normalized = (file_type or "").lower()
        if extension == ".md" or "markdown" in normalized:
            return "markdown"
        if extension in cls.CODE_EXTENSIONS or normalized.startswith("text/x-"):
            return "code"
        return "recursive"
