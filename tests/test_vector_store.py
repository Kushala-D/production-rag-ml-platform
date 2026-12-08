
import json

import faiss
import numpy as np
import pytest

import src.retrieval.vector_store as vector_store


@pytest.fixture
def temporary_vector_store(tmp_path, monkeypatch):
    monkeypatch.setattr(
        vector_store,
        "VECTOR_STORE_PATH",
        tmp_path,
    )
    monkeypatch.setattr(
        vector_store,
        "INDEX_FILE",
        tmp_path / "faiss.index",
    )
    monkeypatch.setattr(
        vector_store,
        "METADATA_FILE",
        tmp_path / "metadata.json",
    )
    return tmp_path


def sample_chunks():
    return [
        {
            "text": "Machine learning is a branch of AI.",
            "source": "ml.pdf",
            "page": 1,
        },
        {
            "text": "Deep learning uses neural networks.",
            "source": "dl.pdf",
            "page": 2,
        },
    ]


def test_build_vector_store_rejects_empty_chunks():
    with pytest.raises(ValueError, match="empty chunks"):
        vector_store.build_vector_store([])


def test_build_vector_store_saves_index_and_metadata(
    temporary_vector_store,
    monkeypatch,
):
    chunks = sample_chunks()

    embeddings = np.array(
        [[1.0, 0.0], [0.0, 1.0]],
        dtype=np.float32,
    )

    monkeypatch.setattr(
        vector_store,
        "generate_embeddings",
        lambda texts: embeddings,
    )

    vector_store.build_vector_store(chunks)

    assert vector_store.INDEX_FILE.exists()
    assert vector_store.METADATA_FILE.exists()

    index = faiss.read_index(str(vector_store.INDEX_FILE))

    assert index.ntotal == 2
    assert index.d == 2

    with open(
        vector_store.METADATA_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    assert metadata == chunks


def test_load_vector_store_rejects_missing_index(
    temporary_vector_store,
):
    with pytest.raises(FileNotFoundError, match="FAISS index not found"):
        vector_store.load_vector_store()


def test_load_vector_store_rejects_missing_metadata(
    temporary_vector_store,
):
    index = faiss.IndexFlatIP(2)
    faiss.write_index(index, str(vector_store.INDEX_FILE))

    with pytest.raises(
        FileNotFoundError,
        match="metadata not found",
    ):
        vector_store.load_vector_store()


def test_load_vector_store_rejects_mismatched_counts(
    temporary_vector_store,
):
    index = faiss.IndexFlatIP(2)
    index.add(
        np.array([[1.0, 0.0]], dtype=np.float32)
    )

    faiss.write_index(index, str(vector_store.INDEX_FILE))

    with open(
        vector_store.METADATA_FILE,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump([], file)

    with pytest.raises(
        ValueError,
        match="counts do not match",
    ):
        vector_store.load_vector_store()


def test_load_vector_store_returns_index_and_metadata(
    temporary_vector_store,
    monkeypatch,
):
    chunks = sample_chunks()

    monkeypatch.setattr(
        vector_store,
        "generate_embeddings",
        lambda texts: np.array(
            [[1.0, 0.0], [0.0, 1.0]],
            dtype=np.float32,
        ),
    )

    vector_store.build_vector_store(chunks)

    index, metadata = vector_store.load_vector_store()

    assert index.ntotal == 2
    assert len(metadata) == 2
    assert metadata == chunks


def test_search_similar_chunks_rejects_empty_query():
    with pytest.raises(ValueError, match="Search query cannot be empty"):
        vector_store.search_similar_chunks("   ")


def test_search_similar_chunks_rejects_invalid_top_k():
    with pytest.raises(ValueError, match="top_k must be at least 1"):
        vector_store.search_similar_chunks("machine learning", top_k=0)


def test_search_similar_chunks_returns_ranked_results(
    temporary_vector_store,
    monkeypatch,
):
    chunks = sample_chunks()

    embeddings = np.array(
        [[1.0, 0.0], [0.0, 1.0]],
        dtype=np.float32,
    )

    monkeypatch.setattr(
        vector_store,
        "generate_embeddings",
        lambda texts: embeddings if len(texts) == 2
        else np.array([[0.9, 0.1]], dtype=np.float32),
    )

    vector_store.build_vector_store(chunks)

    results = vector_store.search_similar_chunks(
        "machine learning",
        top_k=2,
    )

    assert len(results) == 2
    assert results[0]["source"] == "ml.pdf"
    assert results[0]["score"] > results[1]["score"]
    assert "score" in results[0]


def test_search_similar_chunks_limits_results_to_available_vectors(
    temporary_vector_store,
    monkeypatch,
):
    chunks = sample_chunks()

    monkeypatch.setattr(
        vector_store,
        "generate_embeddings",
        lambda texts: np.array(
            [[1.0, 0.0], [0.0, 1.0]]
            if len(texts) == 2
            else [[1.0, 0.0]],
            dtype=np.float32,
        ),
    )

    vector_store.build_vector_store(chunks)

    results = vector_store.search_similar_chunks(
        "machine learning",
        top_k=10,
    )

    assert len(results) == 2


def test_add_documents_rejects_empty_chunks():
    with pytest.raises(ValueError, match="empty chunks"):
        vector_store.add_documents_to_vector_store([])


def test_add_documents_appends_to_existing_index(
    temporary_vector_store,
    monkeypatch,
):
    original_chunks = sample_chunks()

    new_chunks = [
        {
            "text": "Natural language processing works with text.",
            "source": "nlp.pdf",
            "page": 3,
        }
    ]

    monkeypatch.setattr(
        vector_store,
        "generate_embeddings",
        lambda texts: np.array(
            [[1.0, 0.0], [0.0, 1.0]]
            if len(texts) == 2
            else [[0.7, 0.7]],
            dtype=np.float32,
        ),
    )

    vector_store.build_vector_store(original_chunks)

    result = vector_store.add_documents_to_vector_store(
        new_chunks
    )

    index, metadata = vector_store.load_vector_store()

    assert result["chunks_added"] == 1
    assert result["total_vectors"] == 3
    assert index.ntotal == 3
    assert len(metadata) == 3
    assert metadata[-1]["source"] == "nlp.pdf"


def test_add_documents_rejects_embedding_dimension_mismatch(
    temporary_vector_store,
    monkeypatch,
):
    original_chunks = sample_chunks()

    monkeypatch.setattr(
        vector_store,
        "generate_embeddings",
        lambda texts: np.array(
            [[1.0, 0.0], [0.0, 1.0]]
            if len(texts) == 2
            else [[1.0, 0.0, 0.0]],
            dtype=np.float32,
        ),
    )

    vector_store.build_vector_store(original_chunks)

    with pytest.raises(
        ValueError,
        match="dimensions do not match",
    ):
        vector_store.add_documents_to_vector_store(
            [{"text": "New document"}]
        )


def test_add_documents_preserves_existing_metadata(
    temporary_vector_store,
    monkeypatch,
):
    original_chunks = sample_chunks()

    new_chunk = {
        "text": "New document content.",
        "source": "new.pdf",
        "page": 4,
    }

    monkeypatch.setattr(
        vector_store,
        "generate_embeddings",
        lambda texts: np.array(
            [[1.0, 0.0], [0.0, 1.0]]
            if len(texts) == 2
            else [[0.5, 0.5]],
            dtype=np.float32,
        ),
    )

    vector_store.build_vector_store(original_chunks)
    vector_store.add_documents_to_vector_store([new_chunk])

    _, metadata = vector_store.load_vector_store()

    assert metadata[:2] == original_chunks
    assert metadata[2] == new_chunk


def test_search_similar_chunks_skips_invalid_faiss_indices(
    monkeypatch,
):
    """Test that invalid FAISS indices are skipped."""

    class MockIndex:
        ntotal = 1

        def search(self, query_embedding, number_of_results):
            scores = np.array(
                [[0.95, 0.0]],
                dtype=np.float32,
            )

            indices = np.array(
                [[0, -1]],
                dtype=np.int64,
            )

            return scores, indices

    metadata = [
        {
            "text": "Machine learning content.",
            "source": "ml.pdf",
            "page": 1,
        }
    ]

    monkeypatch.setattr(
        vector_store,
        "load_vector_store",
        lambda: (MockIndex(), metadata),
    )

    monkeypatch.setattr(
        vector_store,
        "generate_embeddings",
        lambda texts: np.array(
            [[1.0, 0.0]],
            dtype=np.float32,
        ),
    )

    results = vector_store.search_similar_chunks(
        "machine learning",
        top_k=2,
    )

    assert len(results) == 1
    assert results[0]["source"] == "ml.pdf"
    assert results[0]["score"] == pytest.approx(0.95)


def test_search_similar_chunks_includes_adjacent_chunks(monkeypatch):
    """Test that neighboring chunks from the same page are included."""

    metadata = [
        {
            "text": "Beginning of the explanation.",
            "metadata": {
                "source": "attention.pdf",
                "page": 5,
                "chunk": 1,
            },
        },
        {
            "text": "Middle of the explanation.",
            "metadata": {
                "source": "attention.pdf",
                "page": 5,
                "chunk": 2,
            },
        },
        {
            "text": "End of the explanation.",
            "metadata": {
                "source": "attention.pdf",
                "page": 5,
                "chunk": 3,
            },
        },
    ]

    class MockIndex:
        ntotal = 3

        def search(self, query_embedding, number_of_results):
            return (
                np.array([[0.95]], dtype=np.float32),
                np.array([[1]], dtype=np.int64),
            )

    monkeypatch.setattr(
        vector_store,
        "load_vector_store",
        lambda: (MockIndex(), metadata),
    )

    monkeypatch.setattr(
        vector_store,
        "generate_embeddings",
        lambda texts: np.array([[1.0, 0.0]], dtype=np.float32),
    )

    results = vector_store.search_similar_chunks(
        "explanation",
        top_k=1,
    )

    assert len(results) == 3
    assert [r["metadata"]["chunk"] for r in results] == [1, 2, 3]
    assert results[1]["score"] == pytest.approx(0.95)
    assert "score" not in results[0]
    assert "score" not in results[2]


def test_search_similar_chunks_removes_duplicate_neighbors(monkeypatch):
    """Test that adjacent chunks are not returned more than once."""

    metadata = [
        {
            "text": "First chunk.",
            "metadata": {
                "source": "attention.pdf",
                "page": 5,
                "chunk": 1,
            },
        },
        {
            "text": "Second chunk.",
            "metadata": {
                "source": "attention.pdf",
                "page": 5,
                "chunk": 2,
            },
        },
        {
            "text": "Third chunk.",
            "metadata": {
                "source": "attention.pdf",
                "page": 5,
                "chunk": 3,
            },
        },
    ]

    class MockIndex:
        ntotal = 3

        def search(self, query_embedding, number_of_results):
            return (
                np.array([[0.95, 0.85]], dtype=np.float32),
                np.array([[1, 2]], dtype=np.int64),
            )

    monkeypatch.setattr(
        vector_store,
        "load_vector_store",
        lambda: (MockIndex(), metadata),
    )

    monkeypatch.setattr(
        vector_store,
        "generate_embeddings",
        lambda texts: np.array([[1.0, 0.0]], dtype=np.float32),
    )

    results = vector_store.search_similar_chunks(
        "explanation",
        top_k=2,
    )

    assert len(results) == 3
    assert [r["metadata"]["chunk"] for r in results] == [1, 2, 3]

    third_chunk = results[2]
    assert third_chunk["score"] == pytest.approx(0.85)
