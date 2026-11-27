from fastapi.testclient import TestClient

from src.api.main import app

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