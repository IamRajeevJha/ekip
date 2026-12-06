from io import BytesIO

from docx import Document

from app.services.document_text_extraction_service import DocumentTextExtractionService, TextExtractionError
import app.services.document_text_extraction_service as extraction_module


def create_docx() -> bytes:
    document = Document()
    document.add_paragraph("Paragraph from Word.")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "First cell"
    table.cell(0, 1).text = "Second cell"
    stream = BytesIO()
    document.save(stream)
    return stream.getvalue()


def test_extracts_paragraphs_and_tables_from_docx():
    text = DocumentTextExtractionService().extract("sample.docx", create_docx())
    assert "Paragraph from Word." in text
    assert "First cell\tSecond cell" in text


def test_extracts_text_from_each_pdf_page(monkeypatch):
    class FakePage:
        def __init__(self, text):
            self.text = text

        def extract_text(self):
            return self.text

    class FakePdfReader:
        def __init__(self, stream):
            assert stream.read(5) == b"%PDF-"
            self.pages = [FakePage("First PDF page"), FakePage("Second PDF page")]

    monkeypatch.setattr(extraction_module, "PdfReader", FakePdfReader)
    text = DocumentTextExtractionService().extract("sample.pdf", b"%PDF-test")
    assert text == "First PDF page\n\nSecond PDF page"


def test_reports_scanned_pdf_without_extractable_text(monkeypatch):
    class FakePage:
        def extract_text(self):
            return None

    class FakePdfReader:
        def __init__(self, stream):
            self.pages = [FakePage()]

    monkeypatch.setattr(extraction_module, "PdfReader", FakePdfReader)
    try:
        DocumentTextExtractionService().extract("scan.pdf", b"%PDF-test")
    except TextExtractionError as exc:
        assert "may require OCR" in str(exc)
    else:
        raise AssertionError("Expected a clear no-text extraction error")


def test_stored_docx_is_extracted_and_chunked_with_document_configuration(client):
    upload = client.post(
        "/api/v1/documents",
        files={"file": ("guide.docx", create_docx(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert upload.status_code == 201, upload.text
    document_id = upload.json()["id"]
    client.patch(
        f"/api/v1/documents/{document_id}",
        json={"custom_metadata": {"chunking": {"strategy": "paragraph", "chunk_size": 100, "chunk_overlap": 10}}},
    )

    response = client.post(f"/api/v1/chunking/documents/{document_id}")
    assert response.status_code == 200, response.text
    assert response.json()["selected_strategy"] == "paragraph"
    assert "Paragraph from Word." in response.json()["chunks"][0]["text"]


def test_stored_document_chunking_allows_run_time_override(client):
    upload = client.post(
        "/api/v1/documents",
        files={"file": ("guide.docx", create_docx(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    document_id = upload.json()["id"]
    response = client.post(
        f"/api/v1/chunking/documents/{document_id}",
        json={"strategy": "fixed_size", "chunk_size": 20, "chunk_overlap": 5},
    )
    assert response.status_code == 200, response.text
    assert response.json()["selected_strategy"] == "fixed_size"
    assert response.json()["chunk_count"] > 1


def test_stored_pdf_is_extracted_and_chunked(client, monkeypatch):
    class FakePage:
        def extract_text(self):
            return "Extracted PDF paragraph."

    class FakePdfReader:
        def __init__(self, stream):
            self.pages = [FakePage()]

    monkeypatch.setattr(extraction_module, "PdfReader", FakePdfReader)
    upload = client.post(
        "/api/v1/documents",
        files={"file": ("guide.pdf", b"%PDF-test", "application/pdf")},
    )
    assert upload.status_code == 201, upload.text
    response = client.post(f"/api/v1/chunking/documents/{upload.json()['id']}")
    assert response.status_code == 200, response.text
    assert "Extracted PDF paragraph." in response.json()["chunks"][0]["text"]
