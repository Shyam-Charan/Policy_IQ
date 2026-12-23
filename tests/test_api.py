"""Contract-level tests for the FastAPI adapter."""
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health_endpoint_is_public_and_does_not_expose_secrets():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "policyiq-api",
        "version": "2.0.0",
    }


def test_protected_endpoint_requires_bearer_token():
    response = client.get("/documents")
    assert response.status_code == 401
    assert "Bearer token" in response.json()["detail"]


def test_invalid_bearer_token_is_rejected():
    response = client.get(
        "/documents",
        headers={"Authorization": "Bearer definitely-not-a-session"},
    )
    assert response.status_code == 401


def test_login_rejects_unconfigured_or_invalid_credentials():
    response = client.post(
        "/auth/login",
        json={"username": "not-a-real-account", "password": "invalid"},
    )
    assert response.status_code == 401
