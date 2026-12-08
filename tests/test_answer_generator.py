
import pytest

import src.generation.answer_generator as generator_module


def test_build_context_from_retrieved_chunks():
    """Test context construction with source and page information."""

    chunks = [
        {
            "text": "Transformers use attention mechanisms.",
            "metadata": {
                "source": "attention.pdf",
                "page": 1,
            },
        },
        {
            "text": "Self-attention processes input tokens.",
            "metadata": {
                "source": "attention.pdf",
                "page": 2,
            },
        },
    ]

    context = generator_module.build_context(chunks)

    assert "[Source 1: attention.pdf, Page 1]" in context
    assert "[Source 2: attention.pdf, Page 2]" in context
    assert "Transformers use attention mechanisms." in context
    assert "Self-attention processes input tokens." in context


def test_empty_retrieval_returns_fallback_answer():
    """Test fallback response when no chunks are retrieved."""

    result = generator_module.generate_answer(
        question="What is a Transformer?",
        retrieved_chunks=[],
    )

    assert "could not find relevant information" in result["answer"]
    assert result["sources"] == []
    assert result["model"] is None


def test_missing_openai_api_key_rejected(monkeypatch):
    """Test handling of missing OpenAI API key."""

    monkeypatch.setattr(
        generator_module,
        "LLM_PROVIDER",
        "openai",
    )

    monkeypatch.setattr(
        generator_module,
        "OPENAI_API_KEY",
        "",
    )

    chunks = [
        {
            "text": "Sample document content.",
            "metadata": {
                "source": "sample.pdf",
                "page": 1,
            },
        }
    ]

    with pytest.raises(
        RuntimeError,
        match="OpenAI API key is not configured.",
    ):
        generator_module.generate_answer(
            question="Test question",
            retrieved_chunks=chunks,
        )


def test_unsupported_llm_provider_rejected(monkeypatch):
    """Test rejection of unsupported LLM providers."""

    monkeypatch.setattr(
        generator_module,
        "LLM_PROVIDER",
        "unsupported",
    )

    monkeypatch.setattr(
        generator_module,
        "OPENAI_API_KEY",
        "test-key",
    )

    chunks = [
        {
            "text": "Sample document content.",
            "metadata": {
                "source": "sample.pdf",
                "page": 1,
            },
        }
    ]

    with pytest.raises(
        ValueError,
        match="Unsupported LLM provider",
    ):
        generator_module.generate_answer(
            question="Test question",
            retrieved_chunks=chunks,
        )


def test_empty_question_rejected():
    """Test rejection of empty questions."""

    with pytest.raises(
        ValueError,
        match="Question cannot be empty.",
    ):
        generator_module.generate_answer(
            question=" ",
            retrieved_chunks=[
                {
                    "text": "Sample content.",
                    "metadata": {
                        "source": "sample.pdf",
                        "page": 1,
                    },
                }
            ],
        )


def test_successful_answer_generation_and_source_deduplication(
    monkeypatch,
):
    """Test mocked OpenAI response and unique source references."""

    captured = {}

    class MockCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)

            class Message:
                content = "  Transformers use self-attention.  "

            class Choice:
                message = Message()

            class Response:
                choices = [Choice()]

            return Response()

    class MockChat:
        completions = MockCompletions()

    class MockClient:
        def __init__(self, api_key):
            captured["api_key"] = api_key
            self.chat = MockChat()

    monkeypatch.setattr(
        generator_module,
        "OpenAI",
        MockClient,
    )

    monkeypatch.setattr(
        generator_module,
        "LLM_PROVIDER",
        "openai",
    )

    monkeypatch.setattr(
        generator_module,
        "OPENAI_API_KEY",
        "test-api-key",
    )

    monkeypatch.setattr(
        generator_module,
        "LLM_MODEL",
        "test-model",
    )

    chunks = [
        {
            "text": "Transformers use self-attention.",
            "metadata": {
                "source": "attention.pdf",
                "page": 1,
            },
        },
        {
            "text": "Attention processes input tokens.",
            "metadata": {
                "source": "attention.pdf",
                "page": 1,
            },
        },
        {
            "text": "Multi-head attention uses multiple heads.",
            "metadata": {
                "source": "attention.pdf",
                "page": 2,
            },
        },
    ]

    result = generator_module.generate_answer(
        question="What is self-attention?",
        retrieved_chunks=chunks,
    )

    assert result["answer"] == (
        "Transformers use self-attention."
    )

    assert result["model"] == "test-model"

    assert result["sources"] == [
        {
            "source": "attention.pdf",
            "page": 1,
        },
        {
            "source": "attention.pdf",
            "page": 2,
        },
    ]

    assert captured["api_key"] == "test-api-key"
    assert captured["model"] == "test-model"
    assert captured["temperature"] == 0.2

    assert "What is self-attention?" in (
        captured["messages"][1]["content"]
    )

    assert "attention.pdf" in (
        captured["messages"][1]["content"]
    )


def test_build_context_with_empty_chunks():
    """Test context construction when no chunks are provided."""

    context = generator_module.build_context([])

    assert context == ""

def test_missing_gemini_api_key_rejected(monkeypatch):
    """Test handling of missing Gemini API key."""

    monkeypatch.setattr(
        generator_module,
        "LLM_PROVIDER",
        "gemini",
    )

    monkeypatch.setattr(
        generator_module,
        "GEMINI_API_KEY",
        "",
    )

    chunks = [
        {
            "text": "Sample document content.",
            "metadata": {
                "source": "sample.pdf",
                "page": 1,
            },
        }
    ]

    with pytest.raises(
        RuntimeError,
        match="Gemini API key is not configured.",
    ):
        generator_module.generate_answer(
            question="Test question",
            retrieved_chunks=chunks,
        )


def test_successful_gemini_answer_generation(monkeypatch):
    """Test mocked Gemini response and source references."""

    captured = {}

    class MockModels:
        def generate_content(self, **kwargs):
            captured.update(kwargs)

            class Response:
                text = "  Gemini uses retrieved context.  "

            return Response()

    class MockClient:
        def __init__(self, api_key):
            captured["api_key"] = api_key
            self.models = MockModels()

    monkeypatch.setattr(
        generator_module.genai,
        "Client",
        MockClient,
    )

    monkeypatch.setattr(
        generator_module,
        "LLM_PROVIDER",
        "gemini",
    )

    monkeypatch.setattr(
        generator_module,
        "GEMINI_API_KEY",
        "test-gemini-api-key",
    )

    monkeypatch.setattr(
        generator_module,
        "LLM_MODEL",
        "test-gemini-model",
    )

    chunks = [
        {
            "text": "Gemini uses retrieved context.",
            "metadata": {
                "source": "sample.pdf",
                "page": 1,
            },
        }
    ]

    result = generator_module.generate_answer(
        question="What does Gemini use?",
        retrieved_chunks=chunks,
    )

    assert result["answer"] == (
        "Gemini uses retrieved context."
    )

    assert result["model"] == "test-gemini-model"

    assert result["sources"] == [
        {
            "source": "sample.pdf",
            "page": 1,
        }
    ]

    assert captured["api_key"] == "test-gemini-api-key"
    assert captured["model"] == "test-gemini-model"
    assert captured["config"].temperature == 0.2
    assert captured["config"].system_instruction is not None

    assert "What does Gemini use?" in captured["contents"]
    assert "sample.pdf" in captured["contents"]