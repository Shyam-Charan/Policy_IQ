"""Gemini Flash chat model factory (LangChain)."""

from __future__ import annotations

from shared import config
from shared.errors import PolicyError


def get_llm():
    """Return a low-temperature ChatGoogleGenerativeAI client for the configured model.

    Raises PolicyError(provider_error) when the key or model ID is missing. The model
    ID must be verified against the live API (see README); nothing is hardcoded.
    """
    if not config.GOOGLE_API_KEY:
        raise PolicyError("provider_error", "The language model is not configured (missing API key).")
    if not config.GEMINI_MODEL:
        raise PolicyError("provider_error", "The language model is not configured (missing model ID).")
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI  # noqa: PLC0415

        return ChatGoogleGenerativeAI(
            model=config.GEMINI_MODEL,
            google_api_key=config.GOOGLE_API_KEY,
            temperature=0.0,
            timeout=config.LLM_TIMEOUT_SECONDS,
            max_retries=1,
        )
    except Exception as exc:
        raise PolicyError("provider_error", "The language model could not be initialised.") from exc


def model_id() -> str | None:
    """Model identifier recorded in the audit log for LLM-generated answers."""
    return config.GEMINI_MODEL or None
