
import pytest

import src.rag_pipeline as rag_module


def test_empty_question_rejected():
    """Test that empty questions are rejected."""

    with pytest.raises(
        ValueError,
        match="Question cannot be empty.",
    ):
        rag_module.ask_question("")


def test_whitespace_question_rejected():
    """Test that whitespace-only questions are rejected."""

    with pytest.raises(
        ValueError,
        match="Question cannot be empty.",
    ):
        rag_module.ask_question("   ")


def test_successful_rag_pipeline(monkeypatch):
    """Test successful retrieval and answer generation."""

    retrieved_chunks = [
        {
            "text": "Transformers use attention mechanisms.",
            "metadata": {
                "source": "attention_is_all_you_need.pdf",
                "page": 1,
            },
        }
    ]

    generated_result = {
        "answer": "Transformers use attention mechanisms.",
        "sources": [
            {
                "source": "attention_is_all_you_need.pdf",
                "page": 1,
            }
        ],
        "model": "gpt-4.1-mini",
    }

    def mock_retrieval(query, top_k):
        assert query == "What is a Transformer?"
        assert top_k == 4
        return retrieved_chunks

    def mock_generation(question, retrieved_chunks):
        assert question == "What is a Transformer?"
        assert retrieved_chunks == retrieved_chunks_expected
        return generated_result

    retrieved_chunks_expected = retrieved_chunks

    monkeypatch.setattr(
        rag_module,
        "search_similar_chunks",
        mock_retrieval,
    )

    monkeypatch.setattr(
        rag_module,
        "generate_answer",
        mock_generation,
    )

    result = rag_module.ask_question(
        "What is a Transformer?"
    )

    assert result["question"] == "What is a Transformer?"
    assert result["answer"] == generated_result["answer"]
    assert result["sources"] == generated_result["sources"]
    assert result["model"] == "gpt-4.1-mini"
    assert result["retrieved_chunks"] == 1


def test_top_k_is_forwarded_to_retrieval(monkeypatch):
    """Test that the requested top_k reaches the retrieval function."""

    captured = {}

    def mock_retrieval(query, top_k):
        captured["top_k"] = top_k
        return []

    def mock_generation(question, retrieved_chunks):
        return {
            "answer": "No relevant information found.",
            "sources": [],
            "model": None,
        }

    monkeypatch.setattr(
        rag_module,
        "search_similar_chunks",
        mock_retrieval,
    )

    monkeypatch.setattr(
        rag_module,
        "generate_answer",
        mock_generation,
    )

    rag_module.ask_question(
        "Test question",
        top_k=6,
    )

    assert captured["top_k"] == 6


def test_retrieval_error_propagates(monkeypatch):
    """Test that retrieval errors are propagated."""

    def mock_retrieval(query, top_k):
        raise RuntimeError("Vector store unavailable.")

    monkeypatch.setattr(
        rag_module,
        "search_similar_chunks",
        mock_retrieval,
    )

    with pytest.raises(
        RuntimeError,
        match="Vector store unavailable.",
    ):
        rag_module.ask_question("Test question")


def test_generation_error_propagates(monkeypatch):
    """Test that answer generation errors are propagated."""

    monkeypatch.setattr(
        rag_module,
        "search_similar_chunks",
        lambda query, top_k: [
            {
                "text": "Sample content.",
                "metadata": {
                    "source": "sample.pdf",
                    "page": 1,
                },
            }
        ],
    )

    def mock_generation(question, retrieved_chunks):
        raise RuntimeError("LLM configuration error.")

    monkeypatch.setattr(
        rag_module,
        "generate_answer",
        mock_generation,
    )

    with pytest.raises(
        RuntimeError,
        match="LLM configuration error.",
    ):
        rag_module.ask_question("Test question")
