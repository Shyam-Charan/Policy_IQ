"""PolicyIQ configuration.

Values are read, in priority order, from:
1. process environment variables,
2. Streamlit secrets (Streamlit Community Cloud: App settings -> Secrets),
3. a local ``.env`` file (development),
4. the defaults below.

Other modules should ``from shared import config`` and read ``config.NAME`` at call
time so tests can monkeypatch values. Secret values are never printed or logged.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from shared.errors import ConfigError

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_KEYS = (
    "GOOGLE_API_KEY",
    "GEMINI_MODEL",
    "EMBEDDING_BACKEND",
    "EMBEDDING_MODEL",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "TOP_K",
    "MIN_SIMILARITY",
    "STORAGE_DIR",
    "AUDIT_DB",
    "DEMO_ADMIN_PASSWORD",
    "DEMO_EMPLOYEE_PASSWORD",
    "DEMO_AUDITOR_PASSWORD",
    "LLM_TIMEOUT_SECONDS",
)


def _load_streamlit_secrets() -> None:
    """Copy Streamlit secrets into the environment without overriding real env vars.

    Only runs when streamlit is installed and a secrets.toml exists, so tests and
    scripts are unaffected.
    """
    try:
        import streamlit as st  # noqa: PLC0415 - optional dependency
    except Exception:  # pragma: no cover - streamlit always installed in this project
        return
    try:
        loader = getattr(st.secrets, "load_if_toml_exists", None)
        if loader is not None and not loader():
            return
        for key in _KEYS:
            if key not in os.environ and key in st.secrets:
                os.environ[key] = str(st.secrets[key])
    except Exception:
        # Missing or malformed secrets file: fall back to .env/defaults silently.
        return


_load_streamlit_secrets()
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _str(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _int(name: str, default: int) -> int:
    raw = _str(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer.") from exc


def _float(name: str, default: float) -> float:
    raw = _str(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number.") from exc


def _path(name: str, default: str) -> Path:
    path = Path(_str(name, default) or default)
    return path if path.is_absolute() else PROJECT_ROOT / path


GOOGLE_API_KEY: str = _str("GOOGLE_API_KEY")
GEMINI_MODEL: str = _str("GEMINI_MODEL")
EMBEDDING_BACKEND: str = _str("EMBEDDING_BACKEND", "local_minilm") or "local_minilm"
EMBEDDING_MODEL: str = (
    _str("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    or "sentence-transformers/all-MiniLM-L6-v2"
)
CHUNK_SIZE: int = _int("CHUNK_SIZE", 800)
CHUNK_OVERLAP: int = _int("CHUNK_OVERLAP", 150)
TOP_K: int = _int("TOP_K", 5)
MIN_SIMILARITY: float = _float("MIN_SIMILARITY", 0.35)
STORAGE_DIR: Path = _path("STORAGE_DIR", "storage")
AUDIT_DB: Path = _path("AUDIT_DB", "storage/policyiq.db")
DEMO_ADMIN_PASSWORD: str = _str("DEMO_ADMIN_PASSWORD")
DEMO_EMPLOYEE_PASSWORD: str = _str("DEMO_EMPLOYEE_PASSWORD")
DEMO_AUDITOR_PASSWORD: str = _str("DEMO_AUDITOR_PASSWORD")
LLM_TIMEOUT_SECONDS: float = _float("LLM_TIMEOUT_SECONDS", 30.0)

SAMPLE_POLICIES_DIR: Path = PROJECT_ROOT / "sample_policies"
SUPPORTED_EMBEDDING_BACKENDS = ("local_minilm", "gemini", "hash")


def validate() -> None:
    """Validate settings; raises ConfigError with a safe message (never a secret)."""
    if CHUNK_SIZE <= 0:
        raise ConfigError("CHUNK_SIZE must be positive.")
    if not 0 <= CHUNK_OVERLAP < CHUNK_SIZE:
        raise ConfigError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE.")
    if TOP_K <= 0:
        raise ConfigError("TOP_K must be positive.")
    if not -1.0 <= MIN_SIMILARITY <= 1.0:
        raise ConfigError("MIN_SIMILARITY must be between -1 and 1.")
    if EMBEDDING_BACKEND not in SUPPORTED_EMBEDDING_BACKENDS:
        raise ConfigError(
            "EMBEDDING_BACKEND must be one of: " + ", ".join(SUPPORTED_EMBEDDING_BACKENDS)
        )
    if EMBEDDING_BACKEND == "gemini" and not GOOGLE_API_KEY:
        raise ConfigError("EMBEDDING_BACKEND=gemini requires GOOGLE_API_KEY.")


def llm_configured() -> bool:
    """True when both a Gemini key and a model ID are configured (not proof of access)."""
    return bool(GOOGLE_API_KEY and GEMINI_MODEL)


def embedding_fingerprint() -> str:
    """Identifies the vector space; vectors from different fingerprints are never mixed."""
    return f"{EMBEDDING_BACKEND}:{EMBEDDING_MODEL}"


validate()
