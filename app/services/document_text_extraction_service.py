"""Extract searchable text from supported stored document formats."""

from io import BytesIO
from pathlib import Path

from docx import Document as WordDocument
from pypdf import PdfReader


class TextExtractionError(ValueError):
    """Raised when a document cannot be converted to text for chunking."""


class DocumentTextExtractionService:
    """Extract text from PDF, DOCX, and UTF-8 text documents."""

    TEXT_EXTENSIONS = {
        ".txt", ".md", ".rst", ".html", ".htm", ".csv", ".json",
        ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".cs", ".go",
        ".rs", ".cpp", ".c", ".h", ".sql", ".sh",
    }

    def extract(self, file_name: str, content: bytes) -> str:
        """Extract text from a PDF, Word DOCX, or supported UTF-8 text file."""
        extension = Path(file_name).suffix.lower()
        try:
            if extension == ".pdf":
                reader = PdfReader(BytesIO(content))
                text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
            elif extension == ".docx":
                document = WordDocument(BytesIO(content))
                paragraphs = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
                tables = ["\n".join("\t".join(cell.text for cell in row.cells) for row in table.rows) for table in document.tables]
                text = "\n\n".join(paragraphs + tables)
            elif extension in self.TEXT_EXTENSIONS:
                text = content.decode("utf-8-sig")
            else:
                raise TextExtractionError(f"Text extraction is not supported for {extension or 'this file type'}")
        except TextExtractionError:
            raise
        except Exception as exc:
            raise TextExtractionError(f"Could not extract text from {file_name}: {exc}") from exc

        if not text.strip():
            raise TextExtractionError(f"No extractable text found in {file_name}; scanned PDFs may require OCR")
        return text
