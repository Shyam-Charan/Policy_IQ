"""Embedding backends.

* ``local_minilm`` - Sentence Transformers all-MiniLM-L6-v2 via langchain-huggingface
  (lazy import, so PyTorch is never imported on the cloud profile).
* ``gemini``      - GoogleGenerativeAIEmbeddings with a verified model ID (cloud profile).
* ``hash``        - deterministic, dependency-free bag-of-words vectors for unit tests
  only; never use it for evaluation or demos.

Only the embedding client is cached (keyed by its fingerprint); no document data is.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading

from langchain_core.embeddings import Embeddings

from shared import config
from shared.errors import PolicyError

_CACHE: dict[str, Embeddings] = {}
_LOCK = threading.Lock()


class HashEmbeddings(Embeddings):
    """Test-only embeddings: hashed, L2-normalised token counts (no semantics)."""

    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.sha256(token.encode()).digest()
            vector[int.from_bytes(digest[:4], "big") % self.dimensions] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def _is_rate_limit(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    text = f"{type(exc).__name__} {exc}"
    return code == 429 or "RESOURCE_EXHAUSTED" in text or "429" in text


class RetryingEmbeddings(Embeddings):
    """Retries rate-limited (HTTP 429) embedding calls with exponential backoff.

    Free-tier Gemini quotas are per minute; a short wait usually succeeds. Other errors
    are raised immediately.
    """

    def __init__(self, inner: Embeddings, attempts: int = 5, base_delay: float = 2.0) -> None:
        self.inner = inner
        self.attempts = attempts
        self.base_delay = base_delay

    def _call(self, func, *args):
        import time  # noqa: PLC0415

        for attempt in range(self.attempts):
            try:
                return func(*args)
            except Exception as exc:
                if not _is_rate_limit(exc) or attempt == self.attempts - 1:
                    raise
                time.sleep(min(self.base_delay * (2**attempt), 30.0))
        raise RuntimeError("unreachable")  # pragma: no cover

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._call(self.inner.embed_documents, texts)

    def embed_query(self, text: str) -> list[float]:
        return self._call(self.inner.embed_query, text)


def _build(backend: str, model: str) -> Embeddings:
    if backend == "hash":
        return HashEmbeddings()
    if backend == "local_minilm":
        try:
            from langchain_huggingface import HuggingFaceEmbeddings  # noqa: PLC0415
        except ImportError as exc:
            raise PolicyError(
                "provider_error",
                "Local embeddings are not installed. Install requirements-local.txt "
                "or set EMBEDDING_BACKEND=gemini.",
            ) from exc
        return HuggingFaceEmbeddings(
            model_name=model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    if backend == "gemini":
        if not config.GOOGLE_API_KEY:
            raise PolicyError("provider_error", "Gemini embeddings need GOOGLE_API_KEY.")
        from langchain_google_genai import GoogleGenerativeAIEmbeddings  # noqa: PLC0415

        return RetryingEmbeddings(
            GoogleGenerativeAIEmbeddings(model=model, google_api_key=config.GOOGLE_API_KEY)
        )
    raise PolicyError("provider_error", "Unsupported embedding backend.")


def get_embeddings() -> Embeddings:
    """Return the (cached) embedding client for the configured profile."""
    fingerprint = config.embedding_fingerprint()
    with _LOCK:
        client = _CACHE.get(fingerprint)
        if client is None:
            try:
                client = _build(config.EMBEDDING_BACKEND, config.EMBEDDING_MODEL)
            except PolicyError:
                raise
            except Exception as exc:
                raise PolicyError(
                    "provider_error", "The embedding model could not be initialised."
                ) from exc
            _CACHE[fingerprint] = client
        return client
