from fastapi.testclient import TestClient

from src.api.main import app

import src.api.main as api_module

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_empty_question_rejected():
    response = client.post(
        "/ask",
        json={"question": ""},
    )

    assert response.status_code == 422


def test_invalid_top_k_rejected():
    response = client.post(
        "/ask",
        json={"question": "Test", "top_k": 0},
    )

    assert response.status_code == 422


def test_top_k_above_limit_rejected():
    response = client.post(
        "/ask",
        json={"question": "Test", "top_k": 11},
    )

    assert response.status_code == 422


def test_question_too_long_rejected():
    response = client.post(
        "/ask",
        json={"question": "x" * 2001},
    )

    assert response.status_code == 422


def test_successful_question_answering(monkeypatch):
    """Test successful RAG question answering."""

    expected_result = {
        "question": "What is the Transformer architecture?",
        "answer": "The Transformer is based on attention mechanisms.",
        "sources": [
            {
                "source": "attention_is_all_you_need.pdf",
                "page": 1,
            }
        ],
        "model": "gpt-4.1-mini",
        "retrieved_chunks": 4,
    }

    monkeypatch.setattr(
        api_module,
        "ask_question",
        lambda question, top_k: expected_result,
    )

    response = client.post(
        "/ask",
        json={
            "question": "What is the Transformer architecture?",
            "top_k": 4,
        },
    )

    assert response.status_code == 200
    assert response.json() == expected_result


def test_invalid_question_returns_400(monkeypatch):
    """Test handling of invalid question processing."""

    def raise_value_error(question, top_k):
        raise ValueError("Invalid question.")

    monkeypatch.setattr(
        api_module,
        "ask_question",
        raise_value_error,
    )

    response = client.post(
        "/ask",
        json={"question": "Test question"},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid question."


def test_missing_llm_configuration_returns_503(monkeypatch):
    """Test handling of missing LLM configuration."""

    def raise_runtime_error(question, top_k):
        raise RuntimeError("OpenAI API key is not configured.")

    monkeypatch.setattr(
        api_module,
        "ask_question",
        raise_runtime_error,
    )

    response = client.post(
        "/ask",
        json={"question": "Test question"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "OpenAI API key is not configured."
    )


def test_unexpected_error_returns_500(monkeypatch):
    """Test handling of unexpected server errors."""

    def raise_exception(question, top_k):
        raise Exception("Unexpected internal error.")

    monkeypatch.setattr(
        api_module,
        "ask_question",
        raise_exception,
    )

    response = client.post(
        "/ask",
        json={"question": "Test question"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "An unexpected error occurred while processing the question."
    )
