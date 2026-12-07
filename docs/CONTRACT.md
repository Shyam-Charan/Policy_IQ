# PolicyIQ Contract v1.1

The canonical, executable contract is [`shared/schemas.py`](../shared/schemas.py) (Pydantic v2).
This page summarises it; if the two ever disagree, the code wins.

## Aliases
- `Role` = `employee | auditor | admin`
- `Status` = `answered | conflict | insufficient_evidence | error`
- `GenerationMode` = `llm | extractive | mock | none`

## Models
| Model | Fields |
|---|---|
| UserContext | user_id, role, workspace_id (server-created, frozen) |
| UploadMeta | document_name, policy_key, version?, effective_date?, approval_status=unknown, allowed_roles=[] |
| DocumentMeta | UploadMeta + document_id |
| UploadInput | filename (.pdf/.docx/.txt), content (<= 5 MiB), metadata |
| PolicyChunk | chunk_id, document, chunk_text, page_number?, section?, passage_ref |
| RetrievedChunk | chunk, similarity_score in [-1, 1] (1 - cosine distance) |
| QuestionRequest | question (1-2000 chars, stripped), mode=qa, document_ids=[] (compare: exactly 2 distinct) |
| DraftCitation / DraftClaim / AnswerDraft | model output: chunk_id + verbatim excerpt; claims; warnings; generation_mode |
| Citation / Claim / ValidationResult | verified output; metadata rebuilt by the validator |
| AnswerResponse | request_id, answer, status, citations, warnings, generation_mode, response_time_ms |
| FeedbackInput | request_id, rating (useful/incorrect), comment? (<= 500) |
| AuditRecord | request_id, user_id, workspace_id, role, request, evidence, response, model_id?, created_at (UTC), feedback |

## Public interfaces
| Module | Function |
|---|---|
| ingestion.vector_store | `create_registry(workspace_id)`, `list_indexed_documents(registry)`, `index_document(chunks, registry)`, `retrieve_chunks(question, document_ids, registry, top_k=5)` |
| ingestion.document_loader | `load_document(upload, document)` |
| ingestion.chunker | `chunk_document(blocks)` |
| ai_engine.rag_chain | `generate_answer(question, evidence)` |
| ai_engine.comparison | `compare_policies(question, evidence)` |
| validation.guardrails | `validate_answer(request, draft, evidence)` |
| services.access_control | `authenticate(username, password)`, `authorized_documents(user, documents)` |
| services.policy_service | `bootstrap_workspace`, `list_documents`, `select_documents`, `ingest_document`, `ask_policy` |
| services.audit | `save_audit`, `save_feedback`, `list_audit` |
| frontend.components | `display_answer(response)` |

Optional additions that keep these signatures compatible: an injectable `llm=` keyword on the two
M2 functions (for tests), a `model_id=` keyword on `save_audit`, and `close_workspace` in the
policy service.

Errors: `shared.errors.PolicyError(code, message)` with code in
`invalid_input, forbidden, no_evidence, conflict, provider_error, storage_error`; `message` is
always safe to display.
