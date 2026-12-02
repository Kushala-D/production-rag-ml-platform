
import pytest

import src.ingestion.text_splitter as text_splitter


def test_split_documents_returns_empty_list_for_empty_input():
    assert text_splitter.split_documents([]) == []


def test_split_documents_preserves_text_and_metadata(monkeypatch):
    class MockSplitter:
        def __init__(self, **kwargs):
            pass

        def split_text(self, text):
            return ["First chunk", "Second chunk"]

    monkeypatch.setattr(
        text_splitter,
        "RecursiveCharacterTextSplitter",
        MockSplitter,
    )

    documents = [
        {
            "text": "Original document text",
            "metadata": {
                "source": "sample.pdf",
                "page": 1,
            },
        }
    ]

    chunks = text_splitter.split_documents(documents)

    assert len(chunks) == 2

    assert chunks[0] == {
        "text": "First chunk",
        "metadata": {
            "source": "sample.pdf",
            "page": 1,
            "chunk": 1,
        },
    }

    assert chunks[1] == {
        "text": "Second chunk",
        "metadata": {
            "source": "sample.pdf",
            "page": 1,
            "chunk": 2,
        },
    }


def test_split_documents_creates_splitter_with_configured_settings(
    monkeypatch,
):
    captured_config = {}

    class MockSplitter:
        def __init__(self, **kwargs):
            captured_config.update(kwargs)

        def split_text(self, text):
            return [text]

    monkeypatch.setattr(
        text_splitter,
        "RecursiveCharacterTextSplitter",
        MockSplitter,
    )

    documents = [
        {
            "text": "Sample document text",
            "metadata": {
                "source": "sample.pdf",
                "page": 1,
            },
        }
    ]

    text_splitter.split_documents(documents)

    assert captured_config["chunk_size"] == text_splitter.CHUNK_SIZE
    assert captured_config["chunk_overlap"] == text_splitter.CHUNK_OVERLAP
    assert captured_config["separators"] == [
        "\n\n",
        "\n",
        ". ",
        " ",
        "",
    ]


def test_split_documents_preserves_metadata_across_multiple_pages(
    monkeypatch,
):
    class MockSplitter:
        def __init__(self, **kwargs):
            pass

        def split_text(self, text):
            return [f"Chunk from {text}"]

    monkeypatch.setattr(
        text_splitter,
        "RecursiveCharacterTextSplitter",
        MockSplitter,
    )

    documents = [
        {
            "text": "Page one",
            "metadata": {
                "source": "sample.pdf",
                "page": 1,
            },
        },
        {
            "text": "Page two",
            "metadata": {
                "source": "sample.pdf",
                "page": 2,
            },
        },
    ]

    chunks = text_splitter.split_documents(documents)

    assert len(chunks) == 2
    assert chunks[0]["metadata"]["page"] == 1
    assert chunks[1]["metadata"]["page"] == 2


def test_split_documents_numbers_chunks_independently_per_page(
    monkeypatch,
):
    class MockSplitter:
        def __init__(self, **kwargs):
            pass

        def split_text(self, text):
            return ["Chunk A", "Chunk B"]

    monkeypatch.setattr(
        text_splitter,
        "RecursiveCharacterTextSplitter",
        MockSplitter,
    )

    documents = [
        {
            "text": "Page one text",
            "metadata": {"source": "sample.pdf", "page": 1},
        },
        {
            "text": "Page two text",
            "metadata": {"source": "sample.pdf", "page": 2},
        },
    ]

    chunks = text_splitter.split_documents(documents)

    assert len(chunks) == 4
    assert [chunk["metadata"]["chunk"] for chunk in chunks] == [
        1, 2, 1, 2
    ]


def test_split_documents_handles_multiple_chunks_from_real_splitter():
    documents = [
        {
            "text": (
                "Machine learning is a branch of artificial intelligence. "
                "Deep learning uses neural networks to learn patterns. "
                "Natural language processing works with human language."
            ),
            "metadata": {
                "source": "sample.pdf",
                "page": 1,
            },
        }
    ]

    chunks = text_splitter.split_documents(documents)

    assert len(chunks) >= 1

    for chunk in chunks:
        assert chunk["text"].strip()
        assert chunk["metadata"]["source"] == "sample.pdf"
        assert chunk["metadata"]["page"] == 1
        assert chunk["metadata"]["chunk"] >= 1


def test_split_documents_rejects_missing_text_key():
    documents = [
        {
            "metadata": {
                "source": "sample.pdf",
                "page": 1,
            }
        }
    ]

    with pytest.raises(KeyError):
        text_splitter.split_documents(documents)
