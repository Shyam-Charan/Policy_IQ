# PolicyIQ: AI-Powered Policy Document Q&A and Compliance Evidence Assistant

PolicyIQ answers questions about policy documents (PDF, DOCX or TXT) using only the retrieved
text. Every answer comes with exact citations: document, version, page, section or passage,
and a verbatim excerpt. It prefers the current approved version of each policy, flags
conflicting or unknown versions, compares two documents clause by clause, and declines when the
documents do not support an answer.

> PolicyIQ provides document-grounded information only. It does not make binding legal or
> compliance decisions. The bundled policies in `sample_policies/` are synthetic test data.

**Stack:** Python 3.11, Streamlit, LangChain, Gemini (via `langchain-google-genai`), ChromaDB,
Sentence Transformers (all-MiniLM-L6-v2), SQLite, Pydantic v2, pytest.

## Quick start (local)

```powershell
cd <repo>
python -m venv .venv            # or reuse an existing Python 3.11 venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-local.txt
Copy-Item .env.example .env     # then edit: GOOGLE_API_KEY, GEMINI_MODEL, DEMO_*_PASSWORD
python -m pytest                # 83 tests, offline except one test that needs the local MiniLM model
python -m streamlit run app.py
```

Log in as `employee`, `auditor` or `admin` with the passwords you set in `.env`. Each login
creates a fresh, isolated workspace and indexes only the sample policies that role may see.

Without `GOOGLE_API_KEY` the app still works in **extractive mode**: it answers only with exact
policy sentences, and each answer is labelled with its mode.

## Requirement coverage

| ID | Requirement | Where |
|---|---|---|
| FR-01 | Ingest PDF/DOCX/TXT; keep title, version, effective date | `ingestion/document_loader.py`, admin upload form, `sample_policies/manifest.json` |
| FR-02 | Chunk, index, retrieve | `ingestion/chunker.py`, `ingestion/vector_store.py` (ChromaDB, cosine) |
| FR-03 | Grounded Q&A with citations | `ai_engine/rag_chain.py`, `validation/guardrails.py` |
| FR-04 | Version awareness | `services/policy_service.py` (`plan_versions`, `select_documents`) |
| FR-05 | Clause comparison | `ai_engine/comparison.py` and the Compare tab |
| FR-06 | Abstention | Similarity threshold, LLM abstention and the evidence gate (fails closed) |
| FR-07 | Access controls | `services/access_control.py`, per-role seed indexing, per-workspace Chroma |
| FR-08 | Feedback and audit | `services/audit.py`, `services/database.py` and the Audit tab (JSON export) |
| FR-09 | Evaluation metrics | `evaluation/evaluate.py` and [docs/EVALUATION.md](docs/EVALUATION.md) |

## Architecture

```
INGEST : Streamlit (app.py, frontend/) -> services.policy_service (auth, admin check, limits)
         -> ingestion.document_loader -> ingestion.chunker -> embeddings + ChromaDB
         -> SQLite documents table
ASK    : UI -> policy_service (workspace check, role filter, version plan)
         -> retrieve_chunks (allowlisted docs only) -> similarity threshold
         -> ai_engine.generate_answer (Gemini structured output | extractive fallback)
         -> validation.validate_answer (evidence gate) -> AnswerResponse -> SQLite audit
COMPARE: same flow; each selected document is retrieved separately; both sides must be cited
```

This is a single-process modular Python app. The UI calls service functions directly; there is
no REST layer and no agent framework. The shared types are in `shared/schemas.py`; see
[docs/CONTRACT.md](docs/CONTRACT.md).

| Folder | Responsibility |
|---|---|
| `shared/` | Contract models, config (env, Streamlit secrets, `.env`), errors, text helpers |
| `ingestion/` | Loaders, chunker, embedding factory, per-workspace Chroma registry |
| `ai_engine/` | Prompts, Gemini factory, Q&A chain, comparison, extractive fallback |
| `validation/` | Citation checker and guardrails |
| `services/` | Authentication, authorization, version selection, orchestration, SQLite audit |
| `frontend/`, `app.py` | Streamlit UI |
| `evaluation/` | Labelled cases, evaluation harness, results |

### Ingestion and chunking
- **PDF:** one block per page (`page_number`, `passage_ref="page N"`). Headings such as
  "Section 4: Claims" inside a page start a new section.
- **DOCX:** paragraphs grouped under their heading (`"paragraphs 3-5"`); each table row is its
  own passage (`"table 1 row 2"`). Page numbers are unknown for DOCX and are left empty.
- **TXT:** UTF-8; sections detected from headings, with line ranges (`"lines 8-10"`).
- **Chunking:** each block is split with `RecursiveCharacterTextSplitter` (800 characters, 150
  overlap), so chunks never cross a page, section or table row.
- **Chunk IDs:** fixed, in the form `<document_id>:<block>:<n>` (for example
  `travel_v2:p1:4`), which makes evaluation labels and citations reproducible.
- **Rejected files:** encrypted, corrupt, empty, scanned (image-only), non-UTF-8 or oversized
  files are rejected with a safe message. Nothing is indexed unless text was extracted.

### Retrieval
- One Chroma collection per document per workspace, using cosine distance. Collection names are
  hashed from the workspace and document IDs.
- The service passes only the authorized document IDs. An empty allowlist returns nothing,
  unknown IDs are rejected, and the search is never widened.
- `similarity_score = 1 - cosine distance`. Evidence below `MIN_SIMILARITY` (default 0.35,
  tuned for MiniLM) is dropped. If nothing remains, the LLM is not called.
- An embedding-profile fingerprint (backend + model) is kept per workspace, so vectors from
  different models are never mixed.

### Generation and validation
- Evidence is sent to Gemini in delimited `<evidence>` blocks marked as untrusted data, at
  temperature 0, with structured output (claims, each with `chunk_id` and a verbatim excerpt).
  Malformed output is retried once.
- If the provider fails or is not configured, PolicyIQ uses an **extractive fallback**: it
  quotes one clearly relevant sentence verbatim, or abstains.
- The **evidence gate** rejects an answer outright, without silently repairing it, if:
  - a citation ID is made up, or an excerpt is not verbatim (whitespace and quote style are
    normalised before comparing);
  - a number or date in the answer is not in the cited excerpts or the document metadata;
  - the answer contains instruction-following text;
  - a QA answer mixes two versions of the same policy;
  - a comparison claim does not cite both documents.
- Citation metadata is always rebuilt from the stored chunk; the model never supplies it.

### Version handling
Documents are grouped by `policy_key`. For QA, the current version is the single approved
document with the latest known `effective_date` that is on or before today.
- **Ties, or an approved version with no date:** reported as `conflict`. PolicyIQ never picks
  one.
- **Superseded or older versions that match the question:** shown as a warning ("answer uses
  the current approved version ...").
- **Best match is a document with no current approval (for example a draft):** the answer is
  declined with an explanation.
- **Explicitly selecting a superseded document for QA:** a warning and no current-policy
  claim.
- **Compare:** works on exactly the two selected documents, including superseded ones, and
  labels each one's status and date.
- **Metadata:** comes from the admin or the seed manifest and is never inferred from file names.

### Security assumptions
- **Demo identities:** `admin`, `employee` and `auditor`, with passwords from secrets. Passwords
  are compared in constant time, the check fails closed when a password is unset, and there is
  no role selector in the UI. This is not production SSO.
- **Workspaces:** each login gets a new workspace ID and its own Chroma index. A seed document
  the role isn't allowed to see is never read or embedded. Admin uploads stay in the admin's own
  workspace.
- **Authorization:** every service call checks that the session's workspace matches the user.
  Document visibility comes from `allowed_roles`, with no admin wildcard.
- **Audit:** reads and feedback are filtered by user ID and workspace. Denied requests are
  audited with a redacted question and no document IDs.
- **Errors and logs:** users see safe messages only; secrets, raw tracebacks and restricted text
  are never displayed or logged. Document and model text is escaped before rendering.
- **Storage:** local storage (`storage/`) can be rebuilt. Streamlit Community Cloud storage is
  ephemeral, so export audit records before a restart.
- **Data:** use only public, synthetic or de-identified documents. The upload form requires an
  attestation.

## Deploying to Streamlit Community Cloud

1. Push the branch to GitHub (`main`, or `integration/full-build` for a preview).
2. At share.streamlit.io choose **Create app**, pick this repository and branch, and set the
   **main file path** to `app.py`.
3. Under **Advanced settings**, choose **Python 3.11**, then paste the secrets from
   [`.streamlit/secrets.toml.example`](.streamlit/secrets.toml.example) with real values.
4. Deploy. The cloud uses `requirements.txt`, which leaves out PyTorch and Sentence
   Transformers, so set `EMBEDDING_BACKEND = "gemini"` and
   `EMBEDDING_MODEL = "gemini-embedding-001"` (verified with a live API call on 2026-12-07).
5. Check the live app: login, a direct question, a comparison, an unanswerable question,
   employee restrictions, feedback, and audit export.

Set `MIN_SIMILARITY = "0.60"` on the cloud. Gemini embeddings score everything higher: in a
spot check, an irrelevant question scored about 0.57 and real answers about 0.77, compared
with 0.17 and 0.73 for MiniLM. The free Gemini tier is rate-limited (HTTP 429). Embedding
calls retry with backoff, but many logins in quick succession can still exhaust the quota. Run
the local app as a backup for the demo.

## Configuration

| Key | Default | Notes |
|---|---|---|
| `GOOGLE_API_KEY` | - | Secret. Without it, extractive mode only |
| `GEMINI_MODEL` | - | Verified: `gemini-3.5-flash-lite` (`gemini-2.5-flash-lite` is closed to new users) |
| `EMBEDDING_BACKEND` | `local_minilm` | `gemini` on the cloud |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | `gemini-embedding-001` on the cloud |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 800 / 150 | Overlap must be smaller than size |
| `TOP_K` | 5 | Per side for comparisons |
| `MIN_SIMILARITY` | 0.35 | Heuristic, not a probability |
| `STORAGE_DIR` / `AUDIT_DB` | `storage` / `storage/policyiq.db` | Gitignored |
| `DEMO_*_PASSWORD` | - | Secrets. Login fails closed when unset |

## Evaluation

`python -m evaluation.evaluate --both` runs 19 labelled cases (direct, comparison, unanswerable,
version and security) for the Gemini and extractive profiles and writes
`evaluation/results.json` and [docs/EVALUATION.md](docs/EVALUATION.md). The latest local run
(MiniLM + `gemini-3.5-flash-lite`):

| Metric | Result |
|---|---|
| Retrieval Recall@5 | 14/14 |
| Citation correctness (automatic) | 15/15 |
| Grounded accuracy | 12/12 |
| Abstention recall | 7/7 |
| Leakage failures | 0 |
| Median latency | ~1.4 s |

The extractive profile scored lower (grounded accuracy 9/12); the report explains why. The test
set is small and synthetic, so treat these numbers as an end-to-end check, not a benchmark.

## HTTP API (v2.0 development branch)

A FastAPI adapter is being developed on the `resume-ready/policyiq-v2` branch. It reuses
the existing policy service for authorization, version selection, retrieval, evidence
validation and audit persistence; it does not duplicate the RAG logic.

To run the API locally, install the optional API profile and start Uvicorn:

```bash
python -m pip install -r requirements-api.txt
uvicorn api.main:app --reload
```

Interactive API documentation: `http://127.0.0.1:8000/docs`.

See [docs/API.md](docs/API.md) for endpoints, authentication flow, limitations and
security assumptions. The API session layer is process-local demo authentication,
not production SSO. The original Streamlit application remains available.

## Development notes

- `scripts/make_sample_policies.py` regenerates the synthetic sample set (needs
  `requirements-dev.txt` for reportlab).
- Tests use a deterministic `hash` embedding backend and a fake LLM, so they run offline. The
  test marked `minilm` uses the real local model.
- Gemini model availability changes over time. Check a model ID with a live call before
  changing `GEMINI_MODEL`.
