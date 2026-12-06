"""Run extraction, chunking, real Ollama embeddings, persistence, and search locally.

Usage:
    ollama pull embeddinggemma
    python scripts/validate_local_indexing.py

The validation uses current repository requirements and architecture content,
converts it into temporary PDF/DOCX documents, and stores the test index in a
temporary SQLite database. Nothing is written to the production database.
"""

from io import BytesIO
from pathlib import Path
import tempfile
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
from app.services.indexing_service import IndexingService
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
    """Run the local-model extraction, indexing, and expected-result smoke checks."""
    provider = OllamaEmbeddingProvider()
    architecture = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
    requirements = (ROOT / "docs" / "REQUIREMENTS.md").read_text(encoding="utf-8")
    pdf_bytes = make_pdf(architecture)
    docx_bytes = make_docx(requirements)

    with tempfile.TemporaryDirectory(prefix="module3-local-validation-") as temp:
        root = Path(temp)
        engine = create_engine(f"sqlite:///{root / 'validation.db'}", connect_args={"check_same_thread": False})
        Base.metadata.create_all(engine)
        try:
            with Session(engine, expire_on_commit=False) as session:
                documents = DocumentService(session, StorageService(LocalStorage(root / "storage")))
                pdf_document = documents.upload("architecture-sample.pdf", pdf_bytes, category="architecture")
                word_document = documents.upload("requirements-sample.docx", docx_bytes, category="requirements")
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

                print(f"provider={provider.provider_name} model={provider.model_name}")
                print(f"model_revision={provider.model_revision}")
                print(f"documents={len(indexed)} chunks={sum(item.chunk_count for item in indexed)} dimensions={indexed[0].dimensions}")
                print(f"indexing_elapsed_seconds={elapsed_seconds:.2f}")
        finally:
            engine.dispose()


if __name__ == "__main__":
    main()
