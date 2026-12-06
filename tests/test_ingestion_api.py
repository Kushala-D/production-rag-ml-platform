
from fastapi.testclient import TestClient

from src.api.main import app
import src.api.main as api_module
import asyncio
from io import BytesIO
from starlette.datastructures import UploadFile


client = TestClient(app)


def test_successful_pdf_ingestion(monkeypatch, tmp_path):
    """Test successful PDF upload and indexing."""

    monkeypatch.setattr(
        api_module,
        "DOCUMENTS_PATH",
        tmp_path,
    )

    monkeypatch.setattr(
        api_module,
        "load_pdf",
        lambda path: [
            {
                "text": "Sample PDF content.",
                "metadata": {
                    "source": path.name,
                    "page": 1,
                },
            }
        ],
    )

    monkeypatch.setattr(
        api_module,
        "split_documents",
        lambda documents: [
            {
                "text": "Sample PDF content.",
                "metadata": {
                    "source": documents[0]["metadata"]["source"],
                    "page": 1,
                    "chunk": 1,
                },
            }
        ],
    )

    monkeypatch.setattr(
        api_module,
        "add_documents_to_vector_store",
        lambda chunks: {
            "chunks_added": 1,
            "total_vectors": 81,
        },
    )

    response = client.post(
        "/ingest",
        files={
            "file": (
                "sample.pdf",
                b"%PDF-1.4 sample content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["filename"] == "sample.pdf"
    assert result["pages_processed"] == 1
    assert result["chunks_added"] == 1
    assert result["total_vectors"] == 81

    assert (tmp_path / "sample.pdf").exists()


def test_non_pdf_extension_rejected():
    """Test rejection of files with unsupported extensions."""

    response = client.post(
        "/ingest",
        files={
            "file": (
                "sample.txt",
                b"Not a PDF",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Only PDF files are supported."
    )


def test_invalid_pdf_content_rejected():
    """Test rejection of files with invalid PDF signatures."""

    response = client.post(
        "/ingest",
        files={
            "file": (
                "invalid.pdf",
                b"This is not a valid PDF.",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "The uploaded file is not a valid PDF."
    )


def test_duplicate_filename_does_not_overwrite_existing_file(
    tmp_path,
    monkeypatch,
):
    """Test that an existing PDF is protected from duplicate uploads."""

    monkeypatch.setattr(
        api_module,
        "DOCUMENTS_PATH",
        tmp_path,
    )

    existing_file = tmp_path / "existing.pdf"
    existing_file.write_bytes(b"Original PDF content")

    response = client.post(
        "/ingest",
        files={
            "file": (
                "existing.pdf",
                b"%PDF-1.4 new content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 409

    assert response.json()["detail"] == (
        "A document with this filename already exists."
    )

    assert existing_file.read_bytes() == b"Original PDF content"

def test_oversized_pdf_rejected():
    """Test rejection of PDFs exceeding the upload size limit."""

    response = client.post(
        "/ingest",
        files={
            "file": (
                "large.pdf",
                b"%PDF-" + b"x" * (10 * 1024 * 1024 + 1),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 413
    assert response.json()["detail"] == (
        "PDF file exceeds the 10 MB upload limit."
    )


def test_pdf_without_extractable_text_rejected(
    tmp_path,
    monkeypatch,
):
    """Test rejection of PDFs without extractable text."""

    monkeypatch.setattr(
        api_module,
        "DOCUMENTS_PATH",
        tmp_path,
    )

    monkeypatch.setattr(
        api_module,
        "load_pdf",
        lambda path: [],
    )

    response = client.post(
        "/ingest",
        files={
            "file": (
                "empty.pdf",
                b"%PDF-1.4 sample content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "No extractable text was found in the PDF."
    )

    assert not (tmp_path / "empty.pdf").exists()


def test_pdf_without_generated_chunks_rejected(
    tmp_path,
    monkeypatch,
):
    """Test rejection when PDF text produces no chunks."""

    monkeypatch.setattr(
        api_module,
        "DOCUMENTS_PATH",
        tmp_path,
    )

    monkeypatch.setattr(
        api_module,
        "load_pdf",
        lambda path: [
            {
                "text": "Sample PDF content.",
                "metadata": {
                    "source": path.name,
                    "page": 1,
                },
            }
        ],
    )

    monkeypatch.setattr(
        api_module,
        "split_documents",
        lambda documents: [],
    )

    response = client.post(
        "/ingest",
        files={
            "file": (
                "no_chunks.pdf",
                b"%PDF-1.4 sample content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "No text chunks could be generated from the PDF."
    )

    assert not (tmp_path / "no_chunks.pdf").exists()

def test_missing_filename_rejected():
    """Test rejection of an uploaded file without a filename."""

    upload = UploadFile(
        filename="",
        file=BytesIO(b"%PDF-1.4 sample content"),
    )

    from fastapi import HTTPException

    try:
        asyncio.run(api_module.ingest_pdf(upload))
        assert False, "Expected HTTPException was not raised."
    except HTTPException as error:
        assert error.status_code == 400
        assert error.detail == "A filename is required."


def test_splitter_value_error_cleans_up_uploaded_file(
    tmp_path,
    monkeypatch,
):
    """Test file cleanup when text splitting raises ValueError."""

    monkeypatch.setattr(
        api_module,
        "DOCUMENTS_PATH",
        tmp_path,
    )

    monkeypatch.setattr(
        api_module,
        "load_pdf",
        lambda path: [{"text": "Sample content."}],
    )

    def raise_value_error(documents):
        raise ValueError("Text splitting failed.")

    monkeypatch.setattr(
        api_module,
        "split_documents",
        raise_value_error,
    )

    response = client.post(
        "/ingest",
        files={
            "file": (
                "split_error.pdf",
                b"%PDF-1.4 sample content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Text splitting failed."

    assert not (tmp_path / "split_error.pdf").exists()


def test_unexpected_ingestion_error_cleans_up_uploaded_file(
    tmp_path,
    monkeypatch,
):
    """Test cleanup when vector-store indexing fails unexpectedly."""

    monkeypatch.setattr(
        api_module,
        "DOCUMENTS_PATH",
        tmp_path,
    )

    monkeypatch.setattr(
        api_module,
        "load_pdf",
        lambda path: [{"text": "Sample content."}],
    )

    monkeypatch.setattr(
        api_module,
        "split_documents",
        lambda documents: [{"text": "Sample chunk."}],
    )

    def raise_exception(chunks):
        raise Exception("Unexpected indexing failure.")

    monkeypatch.setattr(
        api_module,
        "add_documents_to_vector_store",
        raise_exception,
    )

    response = client.post(
        "/ingest",
        files={
            "file": (
                "index_error.pdf",
                b"%PDF-1.4 sample content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "An unexpected error occurred during PDF ingestion."
    )

    assert not (tmp_path / "index_error.pdf").exists()


def test_value_error_before_file_save(
    monkeypatch,
):
    """Test ValueError handling when PDF saving has not started."""

    class FailingDocumentsPath:
        def mkdir(self, *args, **kwargs):
            raise ValueError("Directory creation failed.")

    monkeypatch.setattr(
        api_module,
        "DOCUMENTS_PATH",
        FailingDocumentsPath(),
    )

    response = client.post(
        "/ingest",
        files={
            "file": (
                "sample.pdf",
                b"%PDF-1.4 sample content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Directory creation failed."
    )


def test_unexpected_error_before_file_save(
    monkeypatch,
):
    """Test unexpected error handling before PDF saving."""

    class FailingDocumentsPath:
        def mkdir(self, *args, **kwargs):
            raise RuntimeError("Directory creation failed unexpectedly.")

    monkeypatch.setattr(
        api_module,
        "DOCUMENTS_PATH",
        FailingDocumentsPath(),
    )

    response = client.post(
        "/ingest",
        files={
            "file": (
                "sample.pdf",
                b"%PDF-1.4 sample content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "An unexpected error occurred during PDF ingestion."
    )
