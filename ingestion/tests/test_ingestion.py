"""M3: extraction, chunk locations, deterministic IDs, retrieval boundaries."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from shared import config
from shared.errors import PolicyError
from shared.schemas import UploadInput

from ingestion.chunker import chunk_document
from ingestion.document_loader import load_document
from ingestion.vector_store import create_registry, index_document, list_indexed_documents, retrieve_chunks
from tests.helpers import make_doc, make_meta

SAMPLES = Path(config.SAMPLE_POLICIES_DIR)


def _load(filename: str, document_id: str):
    manifest = {r["filename"]: r for r in json.loads((SAMPLES / "manifest.json").read_text())}
    meta = make_meta(**manifest[filename]["metadata"])
    doc = make_doc(document_id, **meta.model_dump())
    upload = UploadInput(filename=filename, content=(SAMPLES / filename).read_bytes(), metadata=meta)
    return chunk_document(load_document(upload, doc))


def test_pdf_pages_sections_and_ids():
    chunks = _load("travel_v2.pdf", "travel_v2")
    by_id = {c.chunk_id: c for c in chunks}
    clause = by_id["travel_v2:p1:4"]
    assert "within 15 days of trip completion" in clause.chunk_text
    assert clause.page_number == 1 and clause.passage_ref == "page 1"
    assert clause.section == "Section 4: Claims"
    assert {c.page_number for c in chunks} == {1, 2}
    assert _load("travel_v2.pdf", "travel_v2") == chunks  # deterministic


def test_docx_paragraphs_and_table_rows():
    chunks = _load("leave_v2.docx", "leave_v2")
    refs = {c.chunk_id: c for c in chunks}
    assert refs["leave_v2:s2:0"].section == "Section 1: Annual Leave"
    assert refs["leave_v2:s2:0"].passage_ref.startswith("paragraph")
    assert refs["leave_v2:s2:0"].page_number is None
    assert refs["leave_v2:t1r2:0"].chunk_text == "Sick leave | 12"
    assert refs["leave_v2:t1r2:0"].passage_ref == "table 1 row 2"


def test_txt_line_ranges():
    chunks = _load("travel_v1.txt", "travel_v1")
    claims = next(c for c in chunks if "30 days" in c.chunk_text)
    assert claims.passage_ref == "lines 8-10"
    assert claims.section == "Section 4: Claims"


def test_long_block_is_split_within_section():
    text = "Section 9: Long\n" + " ".join(f"Sentence number {i} about expenses." for i in range(200))
    meta = make_meta()
    doc = make_doc("long_doc")
    chunks = chunk_document(load_document(UploadInput(filename="l.txt", content=text.encode(), metadata=meta), doc))
    assert len(chunks) > 1
    assert all(len(c.chunk_text) <= config.CHUNK_SIZE for c in chunks)
    assert [c.chunk_id for c in chunks] == [f"long_doc:s1:{i}" for i in range(len(chunks))]
    assert {c.section for c in chunks} == {"Section 9: Long"}


@pytest.mark.parametrize(
    "filename,content",
    [
        ("bad.pdf", b"%PDF-1.4 this is not really a pdf"),
        ("bad.docx", b"not a zip file"),
        ("bad.txt", b"\xff\xfe\xfa invalid utf8 \xc3\x28"),
        ("empty.txt", b""),
        ("blank.txt", b"   \n\n  "),
    ],
)
def test_unreadable_files_are_rejected_safely(filename, content):
    upload = UploadInput(filename=filename, content=content, metadata=make_meta())
    with pytest.raises(PolicyError) as info:
        load_document(upload, make_doc("bad"))
    assert info.value.code == "invalid_input"


def test_image_only_pdf_is_rejected():
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    upload = UploadInput(filename="scan.pdf", content=buffer.getvalue(), metadata=make_meta())
    with pytest.raises(PolicyError, match="No extractable text"):
        load_document(upload, make_doc("scan"))


def test_index_and_retrieve_respect_allowlist():
    registry = create_registry("ws-1")
    index_document(_load("travel_v2.pdf", "travel_v2"), registry)
    index_document(_load("travel_v1.txt", "travel_v1"), registry)
    assert {d.document_id for d in list_indexed_documents(registry)} == {"travel_v2", "travel_v1"}

    assert retrieve_chunks("claims submitted days", [], registry) == []  # never widened
    only_v2 = retrieve_chunks("claims submitted days", ["travel_v2"], registry, top_k=3)
    assert only_v2 and all(r.chunk.document.document_id == "travel_v2" for r in only_v2)
    scores = [r.similarity_score for r in only_v2]
    assert scores == sorted(scores, reverse=True)
    with pytest.raises(PolicyError):
        retrieve_chunks("q", ["unknown_doc"], registry)
    with pytest.raises(PolicyError):  # duplicate indexing
        index_document(_load("travel_v2.pdf", "travel_v2"), registry)


def test_identical_text_scores_near_one():
    registry = create_registry("ws-identical")
    chunks = _load("travel_v2.pdf", "travel_v2")
    index_document(chunks, registry)
    target = next(c for c in chunks if c.chunk_id == "travel_v2:p1:4")
    top = retrieve_chunks(target.chunk_text, ["travel_v2"], registry, top_k=1)[0]
    assert top.chunk.chunk_id == "travel_v2:p1:4"
    assert top.similarity_score == pytest.approx(1.0, abs=1e-3)


def test_workspaces_are_isolated():
    a = create_registry("ws-a")
    b = create_registry("ws-b")
    index_document(_load("travel_v2.pdf", "travel_v2"), a)
    assert list_indexed_documents(b) == []
    with pytest.raises(PolicyError):
        retrieve_chunks("claims", ["travel_v2"], b)


def test_profile_change_requires_rebuild(monkeypatch):
    registry = create_registry("ws-profile")
    index_document(_load("travel_v2.pdf", "travel_v2"), registry)
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "different-model")
    with pytest.raises(PolicyError) as info:
        retrieve_chunks("claims", ["travel_v2"], registry)
    assert info.value.code == "storage_error"


def test_failed_indexing_leaves_no_registered_document(monkeypatch):
    registry = create_registry("ws-fail")
    chunks = _load("travel_v2.pdf", "travel_v2")
    from langchain_chroma import Chroma

    def boom(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(Chroma, "add_texts", boom)
    with pytest.raises(PolicyError) as info:
        index_document(chunks, registry)
    assert info.value.code == "storage_error"
    assert list_indexed_documents(registry) == []


def test_retrying_embeddings_backs_off_on_429_only():
    from ingestion.embeddings import HashEmbeddings, RetryingEmbeddings

    class Flaky(HashEmbeddings):
        def __init__(self, failures, exc):
            super().__init__()
            self.failures, self.exc, self.calls = failures, exc, 0

        def embed_query(self, text):
            self.calls += 1
            if self.calls <= self.failures:
                raise self.exc
            return super().embed_query(text)

    class RateLimited(Exception):
        code = 429

    flaky = Flaky(2, RateLimited("RESOURCE_EXHAUSTED"))
    assert len(RetryingEmbeddings(flaky, base_delay=0).embed_query("x")) == 256
    assert flaky.calls == 3
    other = Flaky(1, ValueError("bad request"))
    with pytest.raises(ValueError):
        RetryingEmbeddings(other, base_delay=0).embed_query("x")
    assert other.calls == 1


@pytest.mark.minilm
def test_minilm_paraphrase_retrieves_deadline_clause(use_minilm):
    registry = create_registry("ws-minilm")
    index_document(_load("travel_v2.pdf", "travel_v2"), registry)
    hits = retrieve_chunks("What is the deadline for filing my travel reimbursement?", ["travel_v2"], registry)
    assert "travel_v2:p1:4" in [h.chunk.chunk_id for h in hits]
