"""Root pytest fixtures: isolated storage, test-only passwords, offline defaults.

Unit tests use the dependency-free ``hash`` embedding backend and no LLM, so they run
offline without secrets. Tests using ``use_minilm`` exercise the real local model.
"""

from __future__ import annotations

import pytest

from shared import config

TEST_PASSWORDS = {
    "DEMO_ADMIN_PASSWORD": "admin-test-pw",
    "DEMO_EMPLOYEE_PASSWORD": "employee-test-pw",
    "DEMO_AUDITOR_PASSWORD": "auditor-test-pw",
}


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    """Every test gets its own storage dir/DB, test passwords and no Gemini access."""
    monkeypatch.setattr(config, "STORAGE_DIR", tmp_path / "storage")
    monkeypatch.setattr(config, "AUDIT_DB", tmp_path / "storage" / "audit.db")
    monkeypatch.setattr(config, "EMBEDDING_BACKEND", "hash")
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "hash-256")
    monkeypatch.setattr(config, "GOOGLE_API_KEY", "")
    monkeypatch.setattr(config, "GEMINI_MODEL", "")
    monkeypatch.setattr(config, "MIN_SIMILARITY", 0.1)  # hash vectors are not semantic
    for key, value in TEST_PASSWORDS.items():
        monkeypatch.setattr(config, key, value)
    yield


@pytest.fixture
def use_minilm(monkeypatch):
    """Switch to the real local MiniLM profile with the production threshold."""
    pytest.importorskip("langchain_huggingface")
    monkeypatch.setattr(config, "EMBEDDING_BACKEND", "local_minilm")
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    monkeypatch.setattr(config, "MIN_SIMILARITY", 0.35)


def login(role: str):
    from services.access_control import authenticate

    return authenticate(role, TEST_PASSWORDS[f"DEMO_{role.upper()}_PASSWORD"])


@pytest.fixture
def employee():
    return login("employee")


@pytest.fixture
def auditor():
    return login("auditor")


@pytest.fixture
def admin():
    return login("admin")


@pytest.fixture
def seeded():
    """Factory: (user, registry) for a role with the seed manifest bootstrapped."""
    from ingestion.vector_store import create_registry
    from services.policy_service import bootstrap_workspace

    def _make(role: str):
        user = login(role)
        registry = create_registry(user.workspace_id)
        bootstrap_workspace(user, registry)
        return user, registry

    return _make
