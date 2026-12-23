"""FastAPI adapter for the existing PolicyIQ service layer.

The API deliberately delegates retrieval, version selection, evidence validation and
audit persistence to the existing services. It does not duplicate policy logic.

Authentication is a lightweight demo session layer for local portfolio use. Sessions
are process-local and are not a substitute for production identity (for example,
Microsoft Entra ID).
"""
from __future__ import annotations

import logging
import secrets
import threading
from dataclasses import dataclass

from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from ingestion.vector_store import IndexRegistry, create_registry
from services.access_control import authenticate
from services.audit import list_audit, save_feedback
from services.policy_service import (
    ask_policy,
    bootstrap_workspace,
    close_workspace,
    list_documents,
)
from shared.errors import PolicyError
from shared.schemas import (
    AnswerResponse,
    AuditRecord,
    DocumentMeta,
    FeedbackInput,
    QuestionRequest,
    UserContext,
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="PolicyIQ API",
    description=(
        "Evidence-grounded policy Q&A API. Answers are produced by the existing "
        "PolicyIQ service layer and include validated citations."
    ),
    version="2.0.0",
)

@dataclass
class Session:
    user: UserContext
    registry: IndexRegistry

_sessions: dict[str, Session] = {}
_sessions_lock = threading.RLock()


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str
    message: str


def _session_from_header(authorization: str | None) -> Session:
    if not authorization:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Bearer token required.")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid authorization header.")
    with _sessions_lock:
        session = _sessions.get(token)
    if session is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Session is invalid or expired.")
    return session


def current_session(authorization: str | None = Header(default=None)) -> Session:
    return _session_from_header(authorization)


@app.exception_handler(PolicyError)
async def policy_error_handler(_, exc: PolicyError):
    mapping = {
        "invalid_input": status.HTTP_422_UNPROCESSABLE_ENTITY,
        "forbidden": status.HTTP_403_FORBIDDEN,
        "no_evidence": status.HTTP_422_UNPROCESSABLE_ENTITY,
        "conflict": status.HTTP_409_CONFLICT,
        "provider_error": status.HTTP_503_SERVICE_UNAVAILABLE,
        "storage_error": status.HTTP_500_INTERNAL_SERVER_ERROR,
    }
    return JSONResponse(
        status_code=mapping.get(exc.code, status.HTTP_500_INTERNAL_SERVER_ERROR),
        content={"detail": exc.message, "code": exc.code},
    )


@app.get("/health", tags=["system"])
def health():
    """Liveness check; does not expose credentials or provider configuration."""
    return {"status": "ok", "service": "policyiq-api", "version": app.version}


@app.post("/auth/login", response_model=LoginResponse, tags=["authentication"])
def login(payload: LoginRequest):
    """Authenticate a configured demo account and bootstrap its isolated workspace."""
    user = authenticate(payload.username, payload.password)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials or account not configured.",
        )

    registry = create_registry(user.workspace_id)
    try:
        bootstrap_workspace(user, registry)
    except Exception:
        close_workspace(user, registry)
        raise

    token = secrets.token_urlsafe(32)
    with _sessions_lock:
        _sessions[token] = Session(user=user, registry=registry)
    return LoginResponse(
        access_token=token,
        role=user.role,
        message="Authenticated. Workspace initialized.",
    )


@app.post("/auth/logout", tags=["authentication"])
def logout(session: Session = Depends(current_session), authorization: str | None = Header(default=None)):
    """Revoke this process-local session and discard its in-memory workspace index."""
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() == "bearer" and token:
        with _sessions_lock:
            _sessions.pop(token, None)
    close_workspace(session.user, session.registry)
    return {"status": "logged_out"}


@app.get("/documents", response_model=list[DocumentMeta], tags=["documents"])
def documents(session: Session = Depends(current_session)):
    """List only documents authorized for the authenticated role."""
    return list_documents(session.user, session.registry)


@app.post("/ask", response_model=AnswerResponse, tags=["policy"])
def ask(payload: QuestionRequest, session: Session = Depends(current_session)):
    """Ask a policy question or compare two documents; citations are evidence-gated."""
    return ask_policy(payload, session.user, session.registry)


@app.get("/audit", response_model=list[AuditRecord], tags=["audit"])
def audit(session: Session = Depends(current_session)):
    """Return audit records scoped to the current user and workspace."""
    return list_audit(session.user)


@app.post("/feedback", tags=["audit"])
def feedback(payload: FeedbackInput, session: Session = Depends(current_session)):
    """Attach useful/incorrect feedback to one of the user's own requests."""
    save_feedback(session.user, payload)
    return {"status": "saved", "request_id": payload.request_id}
