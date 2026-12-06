"""Composable chunking algorithms implementing the Strategy pattern."""

import re
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ChunkingOptions:
    size: int = 1000
    overlap: int = 100
    semantic_threshold: float = 0.15


ChunkPiece = tuple[str, dict[str, Any]]


class ChunkingStrategy(ABC):
    """Base contract for a strategy; implementations return text plus chunk metadata."""

    name: str

    @abstractmethod
    def split(self, text: str, options: ChunkingOptions) -> list[ChunkPiece]:
        """Split source text into strategy-specific pieces."""


def fixed_pieces(text: str, size: int, overlap: int) -> list[ChunkPiece]:
    step = size - overlap
    return [(text[i:i + size], {}) for i in range(0, len(text), step) if text[i:i + size].strip()]


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def group_units(units: list[str], size: int, overlap: int) -> list[ChunkPiece]:
    pieces: list[ChunkPiece] = []
    current = ""
    for unit in units:
        if len(unit) > size:
            if current:
                pieces.append((current, {}))
                current = ""
            pieces.extend(fixed_pieces(unit, size, overlap))
        elif current and len(current) + len(unit) + 1 > size:
            pieces.append((current, {}))
            carry = current[-overlap:] if overlap else ""
            current = (carry + "\n" + unit).strip()
        else:
            current = f"{current}\n{unit}".strip()
    if current:
        pieces.append((current, {}))
    return pieces


class FixedSizeStrategy(ChunkingStrategy):
    """Split text at exact character windows.

    Each chunk contains at most ``size`` characters; the next window starts
    ``overlap`` characters before the previous window ends. This is a simple,
    predictable fallback when preserving language or document structure is not
    important. The API selects it only when explicitly requested.
    """

    name = "fixed_size"

    def split(self, text: str, options: ChunkingOptions) -> list[ChunkPiece]:
        return fixed_pieces(text, options.size, options.overlap)


class TokenStrategy(ChunkingStrategy):
    """Split on whitespace-delimited words while preserving source slices.

    ``size`` and ``overlap`` count words rather than characters. This keeps a
    chunk's word count predictable, but it is not a model tokenizer and does
    not estimate subword tokens. The API selects it only when explicitly
    requested.
    """

    name = "token"

    def split(self, text: str, options: ChunkingOptions) -> list[ChunkPiece]:
        matches = list(re.finditer(r"\S+", text))
        step = options.size - options.overlap
        result = []
        for i in range(0, len(matches), step):
            group = matches[i:i + options.size]
            if group:
                result.append((text[group[0].start():group[-1].end()], {"unit": "words"}))
        return result


class SentenceStrategy(ChunkingStrategy):
    """Group sentences until the next sentence would exceed the size limit.

    Sentence endings and line breaks define candidate boundaries. Oversized
    sentences are split into character windows. The API selects this strategy
    only when explicitly requested.
    """

    name = "sentence"

    def split(self, text: str, options: ChunkingOptions) -> list[ChunkPiece]:
        return group_units(sentences(text), options.size, options.overlap)


class ParagraphStrategy(ChunkingStrategy):
    """Keep paragraphs intact when possible, grouping them up to the size limit.

    Blank lines mark paragraph boundaries. Long individual paragraphs fall
    back to character windows; shorter neighboring paragraphs share a chunk
    when they fit. The API selects this strategy only when explicitly
    requested.
    """

    name = "paragraph"

    def split(self, text: str, options: ChunkingOptions) -> list[ChunkPiece]:
        return group_units(paragraphs(text), options.size, options.overlap)


class RecursiveStrategy(ChunkingStrategy):
    """Prefer paragraph boundaries, then sentence boundaries, before splitting.

    Paragraphs are the first grouping unit. If there are no blank-line
    paragraphs, sentences are used. Oversized units are split into fixed
    character windows. Automatic selection uses this general-purpose strategy
    for document types without a more specific handler.
    """

    name = "recursive"

    def split(self, text: str, options: ChunkingOptions) -> list[ChunkPiece]:
        return group_units(paragraphs(text) or sentences(text), options.size, options.overlap)


class MarkdownStrategy(ChunkingStrategy):
    """Split Markdown by heading sections and repeat each section heading.

    Heading lines separate sections and are prepended to that section's
    chunks as context, with the heading also recorded in chunk metadata.
    Section content is then divided to fit the configured size. Automatic
    selection uses this for Markdown filenames or Markdown MIME types.
    """

    name = "markdown"

    def split(self, text: str, options: ChunkingOptions) -> list[ChunkPiece]:
        sections = re.split(r"(?m)^(#{1,6}\s+.+)$", text)
        heading = ""
        result: list[ChunkPiece] = []
        for part in sections:
            if not part.strip():
                continue
            if re.match(r"#{1,6}\s+", part):
                heading = part.strip()
                continue
            prefix = f"{heading}\n" if heading else ""
            for piece, _ in group_units([part.strip()], max(1, options.size - len(prefix)), options.overlap):
                result.append((prefix + piece, {"heading": heading} if heading else {}))
        return result


class CodeStrategy(ChunkingStrategy):
    """Prefer source-code declaration boundaries before enforcing chunk size.

    Lines beginning with common function, class, export, visibility, or region
    declarations start a new block. Blocks are grouped or split to fit the
    configured size. This is a lightweight heuristic rather than a language
    parser. Automatic selection uses this for known source extensions and
    ``text/x-*`` MIME types.
    """

    name = "code"
    _boundary = re.compile(r"^(\s*(?:async\s+)?(?:def|class|function|export|public|private|protected)\b|\s*#\s*region)")

    def split(self, text: str, options: ChunkingOptions) -> list[ChunkPiece]:
        blocks: list[str] = []
        current: list[str] = []
        for line in text.splitlines():
            if self._boundary.match(line) and current:
                blocks.append("\n".join(current))
                current = []
            current.append(line)
        if current:
            blocks.append("\n".join(current))
        return [piece for block in blocks for piece in group_units([block], options.size, options.overlap)]


class SemanticStrategy(ChunkingStrategy):
    """Group adjacent sentences by lexical similarity without external models.

    Each sentence is represented by word counts; cosine similarity against the
    previous sentence decides whether to continue the current group. A low
    score or reaching the size limit starts a new group. This inexpensive
    heuristic does not understand synonyms like an embedding model would; the
    configurable semantic threshold controls how readily topics split. The
    API selects it only when explicitly requested.
    """

    name = "semantic"

    def split(self, text: str, options: ChunkingOptions) -> list[ChunkPiece]:
        groups: list[ChunkPiece] = []
        current: list[str] = []
        previous: Counter[str] = Counter()
        for sentence in sentences(text):
            words = Counter(re.findall(r"[a-z0-9]+", sentence.lower()))
            dot = sum(value * previous.get(word, 0) for word, value in words.items())
            norm = (sum(v * v for v in words.values()) * sum(v * v for v in previous.values())) ** 0.5
            similarity = dot / norm if norm else 0.0
            if current and (len(" ".join(current)) + len(sentence) + 1 > options.size or similarity < options.semantic_threshold):
                groups.extend((piece, {"similarity_split": True}) for piece, _ in group_units([" ".join(current)], options.size, options.overlap))
                current = current[-1:] if options.overlap else []
            current.append(sentence)
            previous = words
        if current:
            groups.extend((piece, {"similarity_split": True}) for piece, _ in group_units([" ".join(current)], options.size, options.overlap))
        return groups
