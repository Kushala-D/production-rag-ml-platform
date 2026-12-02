
import pytest

import src.ingestion.pdf_loader as pdf_loader


def test_load_pdf_rejects_missing_file(tmp_path):
    missing_file = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError, match="PDF file not found"):
        pdf_loader.load_pdf(missing_file)


def test_load_pdf_rejects_non_pdf_file(tmp_path):
    text_file = tmp_path / "document.txt"
    text_file.write_text("Sample text", encoding="utf-8")

    with pytest.raises(ValueError, match="Only PDF files are supported"):
        pdf_loader.load_pdf(text_file)


def test_load_pdf_extracts_text_and_page_metadata(
    tmp_path,
    monkeypatch,
):
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(b"%PDF-mock")

    class MockPage:
        def __init__(self, text):
            self.text = text

        def extract_text(self):
            return self.text

    class MockPdfReader:
        def __init__(self, file_path):
            assert file_path == str(pdf_file)
            self.pages = [
                MockPage("  First page text  "),
                MockPage("Second page text"),
            ]

    monkeypatch.setattr(
        pdf_loader,
        "PdfReader",
        MockPdfReader,
    )

    documents = pdf_loader.load_pdf(pdf_file)

    assert len(documents) == 2

    assert documents[0] == {
        "text": "First page text",
        "metadata": {
            "source": "sample.pdf",
            "page": 1,
        },
    }

    assert documents[1] == {
        "text": "Second page text",
        "metadata": {
            "source": "sample.pdf",
            "page": 2,
        },
    }


def test_load_pdf_skips_blank_pages(
    tmp_path,
    monkeypatch,
):
    pdf_file = tmp_path / "blank_pages.pdf"
    pdf_file.write_bytes(b"%PDF-mock")

    class MockPage:
        def __init__(self, text):
            self.text = text

        def extract_text(self):
            return self.text

    class MockPdfReader:
        def __init__(self, file_path):
            self.pages = [
                MockPage("First page"),
                MockPage("   "),
                MockPage(""),
                MockPage("Last page"),
            ]

    monkeypatch.setattr(
        pdf_loader,
        "PdfReader",
        MockPdfReader,
    )

    documents = pdf_loader.load_pdf(pdf_file)

    assert len(documents) == 2
    assert documents[0]["metadata"]["page"] == 1
    assert documents[1]["metadata"]["page"] == 4


def test_load_pdf_handles_pages_without_extractable_text(
    tmp_path,
    monkeypatch,
):
    pdf_file = tmp_path / "image_only.pdf"
    pdf_file.write_bytes(b"%PDF-mock")

    class MockPage:
        def extract_text(self):
            return None

    class MockPdfReader:
        def __init__(self, file_path):
            self.pages = [MockPage(), MockPage()]

    monkeypatch.setattr(
        pdf_loader,
        "PdfReader",
        MockPdfReader,
    )

    documents = pdf_loader.load_pdf(pdf_file)

    assert documents == []


def test_load_pdf_accepts_uppercase_pdf_extension(
    tmp_path,
    monkeypatch,
):
    pdf_file = tmp_path / "sample.PDF"
    pdf_file.write_bytes(b"%PDF-mock")

    class MockPage:
        def extract_text(self):
            return "Sample extracted text"

    class MockPdfReader:
        def __init__(self, file_path):
            self.pages = [MockPage()]

    monkeypatch.setattr(
        pdf_loader,
        "PdfReader",
        MockPdfReader,
    )

    documents = pdf_loader.load_pdf(pdf_file)

    assert len(documents) == 1
    assert documents[0]["metadata"]["source"] == "sample.PDF"
