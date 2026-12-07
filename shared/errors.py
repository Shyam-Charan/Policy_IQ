"""Safe, typed errors shared by every PolicyIQ module."""

from __future__ import annotations

ERROR_CODES = frozenset(
    {"invalid_input", "forbidden", "no_evidence", "conflict", "provider_error", "storage_error"}
)


class PolicyError(Exception):
    """An error whose ``message`` is safe to show to the user.

    Never put secrets, raw provider traces or restricted passage text in ``message``.
    """

    def __init__(self, code: str, message: str) -> None:
        if code not in ERROR_CODES:
            raise ValueError(f"Unknown PolicyError code: {code!r}")
        super().__init__(message)
        self.code = code
        self.message = message

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"PolicyError(code={self.code!r}, message={self.message!r})"


class ConfigError(Exception):
    """Raised when configuration values are invalid (never includes secret values)."""
