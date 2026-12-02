
import numpy as np
import pytest

import src.retrieval.embeddings as embeddings_module


def test_get_embedding_model_loads_model_once(monkeypatch):
    calls = []

    class MockSentenceTransformer:
        def __init__(self, model_name):
            calls.append(model_name)

    monkeypatch.setattr(
        embeddings_module,
        "SentenceTransformer",
        MockSentenceTransformer,
    )
    monkeypatch.setattr(embeddings_module, "_model", None)

    first_model = embeddings_module.get_embedding_model()
    second_model = embeddings_module.get_embedding_model()

    assert first_model is second_model
    assert len(calls) == 1
    assert calls[0] == embeddings_module.EMBEDDING_MODEL


def test_generate_embeddings_rejects_empty_input():
    with pytest.raises(
        ValueError,
        match="empty text list",
    ):
        embeddings_module.generate_embeddings([])


def test_generate_embeddings_returns_numpy_array(monkeypatch):
    expected_embeddings = np.array(
        [[0.6, 0.8], [0.8, 0.6]],
        dtype=np.float32,
    )

    class MockModel:
        def encode(self, texts, **kwargs):
            assert texts == ["first text", "second text"]
            assert kwargs["convert_to_numpy"] is True
            assert kwargs["normalize_embeddings"] is True
            assert kwargs["show_progress_bar"] is True

            return expected_embeddings

    monkeypatch.setattr(
        embeddings_module,
        "get_embedding_model",
        lambda: MockModel(),
    )

    result = embeddings_module.generate_embeddings(
        ["first text", "second text"]
    )

    assert isinstance(result, np.ndarray)
    assert result.shape == (2, 2)
    np.testing.assert_array_equal(result, expected_embeddings)
