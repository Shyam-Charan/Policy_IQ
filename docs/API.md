# PolicyIQ HTTP API (v2.0 development branch)

This API is an HTTP adapter around the existing PolicyIQ service layer. It deliberately
reuses the established authorization, version selection, retrieval, generation,
evidence-validation and audit functions rather than implementing a second RAG pipeline.

## Run locally

Use Python 3.11.

```bash
python -m pip install -r requirements-api.txt
uvicorn api.main:app --reload
```

OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.

The existing PolicyIQ environment variables are still required for the selected embedding
and LLM providers. Configure the demo account passwords using the existing
`DEMO_ADMIN_PASSWORD`, `DEMO_EMPLOYEE_PASSWORD` and `DEMO_AUDITOR_PASSWORD` settings.
Without a Gemini API key/model, the existing extractive answer fallback remains available
when the selected embedding backend is configured.

## Endpoints

| Method | Path | Purpose | Authentication |
|---|---|---|---|
| GET | `/health` | Liveness check | Public |
| POST | `/auth/login` | Authenticate and initialize a workspace | Public |
| POST | `/auth/logout` | Revoke session and discard workspace index | Bearer |
| GET | `/documents` | List role-authorized documents | Bearer |
| POST | `/ask` | Grounded Q&A or two-document comparison | Bearer |
| GET | `/audit` | Read current user's workspace audit records | Bearer |
| POST | `/feedback` | Submit feedback on an owned request | Bearer |

### Example request flow

1. POST `/auth/login` with `{"username":"employee","password":"..."}`.
2. Keep the returned `access_token` private and send it as `Authorization: Bearer <token>`.
3. GET `/documents` to see the documents available to the current role.
4. POST `/ask` with `{"question":"What is the travel approval process?","mode":"qa"}`.
5. Inspect the response status, citations, warnings and generation mode.

For comparisons, send `mode: "compare"` and exactly two distinct authorized
`document_ids` returned by `/documents`.

## Security and scope

- The login endpoint uses the existing server-side username-to-role mapping. The caller
  cannot choose their own role or workspace.
- Each login receives a fresh workspace and a random bearer token.
- Document authorization, retrieval allowlists, evidence validation and audit scoping
  remain in the existing service modules.
- Tokens and session state are process-local. Restarting the API invalidates all sessions.
- This is a portfolio/demo authentication layer, not production SSO. A production
  deployment should use Microsoft Entra ID or another managed identity provider,
  TLS, durable session/revocation storage, rate limiting and secret management.
- The API currently exposes document listing, Q&A, comparison, audit and feedback.
  Administrative document upload is still available through the existing Streamlit UI;
  a separately authenticated upload endpoint is a later milestone.
