"""Demo authentication and document-level authorization (FR-07).

Server-side account-to-role mapping; passwords come from DEMO_*_PASSWORD settings. This
is a demo identity layer, not production SSO.
"""

from __future__ import annotations

import hmac
import uuid

from shared import config
from shared.schemas import DocumentMeta, Role, UserContext

# username -> (role, name of the config attribute holding the password)
_ACCOUNTS: dict[str, tuple[Role, str]] = {
    "admin": ("admin", "DEMO_ADMIN_PASSWORD"),
    "policyiq": ("admin", "DEMO_ADMIN_PASSWORD"),  # team demo login, full admin access
    "employee": ("employee", "DEMO_EMPLOYEE_PASSWORD"),
    "auditor": ("auditor", "DEMO_AUDITOR_PASSWORD"),
}
_DUMMY = "policyiq-no-such-account"


def authenticate(username: str, password: str) -> UserContext | None:
    """Return a fresh UserContext (new workspace) for valid credentials, else None.

    Fails closed: unknown users, empty passwords and unset secrets are all rejected.
    Comparison is constant-time.
    """
    account = _ACCOUNTS.get((username or "").strip().lower())
    expected = getattr(config, account[1], "") if account else ""
    supplied = password or ""
    # Always run one comparison so timing does not reveal which usernames exist.
    matches = hmac.compare_digest(
        supplied.encode("utf-8"), (expected or _DUMMY).encode("utf-8")
    )
    if not account or not expected or not supplied or not matches:
        return None
    username_key = (username or "").strip().lower()
    return UserContext(user_id=username_key, role=account[0], workspace_id=uuid.uuid4().hex)


def authorized_documents(user: UserContext, documents: list[DocumentMeta]) -> list[DocumentMeta]:
    """Only documents whose allowed_roles include the user's role (no admin wildcard)."""
    return [doc for doc in documents if user.role in doc.allowed_roles]


def configured_accounts() -> list[str]:
    """Usernames whose password secret is set (for the login hint; never the secrets)."""
    return [name for name, (_, attr) in _ACCOUNTS.items() if getattr(config, attr, "")]
