"""Run local Ollama embedding/search and grounded chat checks against real content.

Usage:
    ollama pull embeddinggemma
    ollama pull llama3.1:8b
    python scripts/validate_local_indexing.py

The validation uses actual repository requirements and architecture content,
converts it into PDF/DOCX documents, and uses in-memory SQLite. Uploaded files
are removed after validation; nothing is written to the application database.
"""

from io import BytesIO
from pathlib import Path
import time
import sys

from docx import Document as WordDocument
from pgvector.sqlalchemy import Vector  # noqa: F401 - verifies runtime vector dependency
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.database import Base
from app.services.chunking_service import ChunkingService
from app.services.document_service import DocumentService
from app.services.embedding_provider import OllamaEmbeddingProvider
from app.services.chat_provider import OllamaChatProvider
from app.services.indexing_service import IndexingService
from app.services.rag_chat_service import RagChatService
from app.services.storage_service import StorageService
from app.storage.local_storage import LocalStorage
import app.models  # noqa: F401 - register all SQLAlchemy models


def make_pdf(source: str) -> bytes:
    """Create a temporary searchable PDF from real repository source text."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})
    })
    stream = DecodedStreamObject()
    lines = [line.strip() for line in source.splitlines() if line.strip()][:55]
    commands = ["BT /F1 9 Tf 40 760 Td 12 TL"]
    for line in lines:
        safe = line.encode("ascii", errors="replace").decode("ascii")[:110]
        escaped = safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        commands.append(f"({escaped}) Tj T*")
    commands.append("ET")
    stream.set_data("\n".join(commands).encode("ascii"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def make_docx(source: str) -> bytes:
    """Create a temporary Word document from real repository source text."""
    document = WordDocument()
    for paragraph in (part.strip() for part in source.split("\n\n") if part.strip()):
        document.add_paragraph(paragraph.replace("#", "").replace("- ", ""))
    output = BytesIO()
    document.save(output)
    return output.getvalue()


def main() -> None:
    """Run local embedding, retrieval, grounded Q&A, suggestions, and usage checks."""
    provider = OllamaEmbeddingProvider()
    chat_provider = OllamaChatProvider()
    architecture = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
    requirements = (ROOT / "docs" / "REQUIREMENTS.md").read_text(encoding="utf-8")
    pdf_bytes = make_pdf(architecture)
    docx_bytes = make_docx(requirements)

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    try:
        with Session(engine, expire_on_commit=False) as session:
            documents = DocumentService(session, StorageService(LocalStorage(ROOT / "storage")))
            created_ids = []
            try:
                pdf_document = documents.upload("architecture-sample.pdf", pdf_bytes, category="architecture")
                word_document = documents.upload("requirements-sample.docx", docx_bytes, category="requirements")
                created_ids.extend([pdf_document.id, word_document.id])
                indexing = IndexingService(session, documents, provider, chunker=ChunkingService())

                started = time.perf_counter()
                indexed = [indexing.index_document(pdf_document.id), indexing.index_document(word_document.id)]
                elapsed_seconds = time.perf_counter() - started
                queries = [
                    ("STORAGE_ROOT", pdf_document.id),
                    ("Ollama pgvector", word_document.id),
                ]
                for query, expected_document_id in queries:
                    _, hits = indexing.search(query, top_k=3)
                    if not hits or hits[0][2].id != expected_document_id:
                        actual = [hit[2].title for hit in hits]
                        raise SystemExit(f"Relevant result check failed for {query!r}; ranked results: {actual}")
                    print(f"PASS query: {query}")
                    print(f"  top result: {hits[0][2].title} (cosine similarity {hits[0][3]:.4f})")

                chat = RagChatService(session, provider, chat_provider)
                qa_started = time.perf_counter()
                answer = chat.ask("What is STORAGE_ROOT used for?", top_k=5)
                qa_elapsed = time.perf_counter() - qa_started
                architecture_source_index = next(
                    (position for position, source in enumerate(answer["sources"]) if source["document_id"] == pdf_document.id),
                    None,
                )
                if architecture_source_index is None:
                    cited = [source["document_title"] for source in answer["sources"]]
                    raise SystemExit(f"Grounded Q&A did not retrieve the architecture PDF: {cited}")
                if f"[S{architecture_source_index + 1}]" not in answer["answer"]:
                    raise SystemExit(f"Grounded answer omitted its source citation: {answer['answer']}")
                expected_trace = ["query_embedding", "vector_match", "context_assembly", "chat_generation"]
                if [step["step"] for step in answer["trace"]] != expected_trace:
                    raise SystemExit(f"RAG trace is incomplete: {answer['trace']}")
                suggestions = chat.suggestions(count=3)
                if not suggestions["suggestions"]:
                    raise SystemExit("The local chat model did not suggest a question from the sample documents")
                print(f"PASS grounded Q&A: {answer['answer']}")
                print(f"  top citation: {answer['sources'][0]['document_title']} (similarity {answer['sources'][0]['similarity']:.4f})")
                print(f"  chat_model={chat_provider.model_name} revision={chat_provider.model_revision} context={chat_provider.num_ctx}")
                print(f"  usage={answer['usage']} elapsed_seconds={qa_elapsed:.2f}")
                print(f"  RAG stages={[(step['step'], step.get('duration_ms'), step.get('matched_count')) for step in answer['trace']]}")
                print(f"PASS suggestions: {suggestions['suggestions']}")
                print(f"  suggestion_usage={suggestions['usage']}")

                print(f"provider={provider.provider_name} model={provider.model_name}")
                print(f"model_revision={provider.model_revision}")
                print(f"documents={len(indexed)} chunks={sum(item.chunk_count for item in indexed)} dimensions={indexed[0].dimensions}")
                print(f"indexing_elapsed_seconds={elapsed_seconds:.2f}")
            finally:
                for document_id in created_ids:
                    documents.delete(document_id)
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
