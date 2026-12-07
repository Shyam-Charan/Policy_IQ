"""Per-workspace ChromaDB index: one cosine collection per authorized document (FR-02, FR-07).

Security boundary: retrieval only ever queries the collections whose document IDs the
service passes in. An empty allowlist returns ``[]``; unknown IDs are rejected. The
search is never widened.
"""

from __future__ import annotations

import hashlib
import shutil
import threading
from pathlib import Path

import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma

from shared import config
from shared.errors import PolicyError
from shared.schemas import DocumentMeta, PolicyChunk, RetrievedChunk

from ingestion.embeddings import get_embeddings


def _hash(value: str, length: int = 32) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


class IndexRegistry:
    """Index of one workspace. The only public attribute is ``workspace_id``."""

    def __init__(self, workspace_id: str) -> None:
        if not workspace_id or not workspace_id.strip():
            raise PolicyError("invalid_input", "A workspace is required.")
        self.workspace_id = workspace_id
        self._path: Path = Path(config.STORAGE_DIR) / "chroma" / _hash(workspace_id)
        self._path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self._path), settings=Settings(anonymized_telemetry=False)
        )
        self._fingerprint = config.embedding_fingerprint()
        self._documents: dict[str, DocumentMeta] = {}
        self._chunks: dict[str, PolicyChunk] = {}
        self._doc_chunk_ids: dict[str, list[str]] = {}
        self._stores: dict[str, Chroma] = {}
        self._lock = threading.RLock()

    # -- internal helpers -------------------------------------------------
    def _collection_name(self, document_id: str) -> str:
        return "doc_" + _hash(f"{self.workspace_id}/{document_id}", 40)

    def _check_profile(self) -> None:
        if config.embedding_fingerprint() != self._fingerprint:
            raise PolicyError(
                "storage_error",
                "The embedding profile changed. Log out and log in again to rebuild the index.",
            )

    def _store(self, document_id: str) -> Chroma:
        return Chroma(
            collection_name=self._collection_name(document_id),
            embedding_function=get_embeddings(),
            client=self._client,
            collection_metadata={"hnsw:space": "cosine"},
        )

    def destroy(self) -> None:
        """Drop all collections and files of this workspace (used on logout/reset)."""
        with self._lock:
            for document_id in list(self._stores):
                try:
                    self._client.delete_collection(self._collection_name(document_id))
                except Exception:
                    pass
            self._stores.clear()
            self._documents.clear()
            self._chunks.clear()
            self._doc_chunk_ids.clear()
        shutil.rmtree(self._path, ignore_errors=True)


def create_registry(workspace_id: str) -> IndexRegistry:
    """Create an isolated index for ``workspace_id``."""
    try:
        return IndexRegistry(workspace_id)
    except PolicyError:
        raise
    except Exception as exc:
        raise PolicyError("storage_error", "The document index could not be created.") from exc


def list_indexed_documents(registry: IndexRegistry) -> list[DocumentMeta]:
    """Metadata of every successfully indexed document in this workspace."""
    with registry._lock:
        return list(registry._documents.values())


def index_document(chunks: list[PolicyChunk], registry: IndexRegistry) -> None:
    """Embed and store chunks of exactly one document; register it only on success."""
    if not chunks:
        raise PolicyError("invalid_input", "No text chunks to index.")
    document = chunks[0].document
    if any(c.document.document_id != document.document_id for c in chunks):
        raise PolicyError("invalid_input", "All chunks must belong to one document.")
    ids = [c.chunk_id for c in chunks]
    if len(set(ids)) != len(ids):
        raise PolicyError("invalid_input", "Chunk IDs must be unique.")

    registry._check_profile()
    with registry._lock:
        if document.document_id in registry._documents:
            raise PolicyError("invalid_input", "This document is already indexed.")
        store = registry._store(document.document_id)
        metadatas = []
        for c in chunks:
            meta = {
                "document_id": document.document_id,
                "chunk_id": c.chunk_id,
                "policy_key": document.policy_key,
                "version": document.version,
                "approval_status": document.approval_status,
                "page_number": c.page_number,
                "passage_ref": c.passage_ref,
                "section": c.section,
            }
            metadatas.append({k: v for k, v in meta.items() if v is not None})
        try:
            store.add_texts(texts=[c.chunk_text for c in chunks], metadatas=metadatas, ids=ids)
        except PolicyError:
            _drop(registry, document.document_id)
            raise
        except Exception as exc:
            _drop(registry, document.document_id)
            raise PolicyError("storage_error", "The document could not be indexed.") from exc

        registry._stores[document.document_id] = store
        registry._documents[document.document_id] = document
        registry._doc_chunk_ids[document.document_id] = ids
        for c in chunks:
            registry._chunks[c.chunk_id] = c


def _drop(registry: IndexRegistry, document_id: str) -> None:
    """Roll back a partially written collection."""
    try:
        registry._client.delete_collection(registry._collection_name(document_id))
    except Exception:
        pass


def retrieve_chunks(
    question: str, document_ids: list[str], registry: IndexRegistry, top_k: int = 5
) -> list[RetrievedChunk]:
    """Rank chunks of the explicitly allowed documents by cosine similarity.

    ``similarity_score = 1 - cosine distance`` (clamped to [-1, 1]); not a probability.
    """
    if not document_ids:
        return []
    if not question or not question.strip():
        raise PolicyError("invalid_input", "A question is required.")
    if top_k <= 0:
        return []
    registry._check_profile()
    with registry._lock:
        unknown = [d for d in document_ids if d not in registry._documents]
        if unknown:
            raise PolicyError("invalid_input", "One or more requested documents are not available.")
        stores = [(d, registry._stores[d]) for d in dict.fromkeys(document_ids)]

    try:
        query_vector = get_embeddings().embed_query(question)
    except PolicyError:
        raise
    except Exception as exc:
        raise PolicyError("provider_error", "The question could not be embedded.") from exc

    results: list[RetrievedChunk] = []
    for document_id, store in stores:
        k = min(top_k, len(registry._doc_chunk_ids.get(document_id, [])))
        if k == 0:
            continue
        try:
            hits = store.similarity_search_by_vector_with_relevance_scores(query_vector, k=k)
        except Exception as exc:
            raise PolicyError("storage_error", "The document index could not be searched.") from exc
        for doc, distance in hits:
            chunk_id = doc.metadata.get("chunk_id")
            chunk = registry._chunks.get(chunk_id)
            # Defensive: only return chunks of the queried, registered document.
            if chunk is None or chunk.document.document_id != document_id:
                continue
            score = max(-1.0, min(1.0, 1.0 - float(distance)))
            results.append(RetrievedChunk(chunk=chunk, similarity_score=score))

    results.sort(key=lambda r: (-r.similarity_score, r.chunk.chunk_id))
    return results[:top_k]
