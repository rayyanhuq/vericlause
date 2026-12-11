from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.helpers import (
    CONTENT_A, CONTENT_B, SHA, FailingLLM, FakeCatalog, ScriptedLLM, StubRetriever, make_chunk, make_hit, make_settings,
)
from tests.test_compare import GOOD_COMPARE
from tests.test_qa import GOOD
from vericlause.api import create_app
from vericlause.llm import MockLLM
from vericlause.models import IngestResult

PDF = b"%PDF-1.7\n" + b"0" * 100


def build_client(llm=None, hits=None, settings=None, runner=None, catalog=None) -> TestClient:
    chunk_a = make_chunk("doc_001", 1, CONTENT_A)
    chunk_b = make_chunk("doc_002", 1, CONTENT_B, path=["ARTICLE 8. TERMINATION", "8.1 Termination for Convenience"])
    retriever = StubRetriever(
        hits if hits is not None else [make_hit(1, chunk_a, 4.208)],
        by_doc={"doc_001": [make_hit(1, chunk_a, 4.2)], "doc_002": [make_hit(1, chunk_b, 3.9)]},
    )

    async def default_runner(path: Path, document_id: str, force: bool) -> IngestResult:
        assert path.exists() and path.name == "contract.pdf"
        return IngestResult(document_id=document_id, doc_sha256=SHA, page_count=3, chunk_count=18, status="ingested")

    app = create_app(
        settings or make_settings(),
        retriever=retriever,
        catalog=catalog or FakeCatalog(),
        llm=llm or MockLLM(),
        ingest_runner=runner or default_runner,
    )
    return TestClient(app)


def test_health_and_listing() -> None:
    with build_client() as client:
        assert client.get("/health").json() == {"status": "ok"}
        docs = client.get("/documents").json()
        assert [d["document_id"] for d in docs] == ["doc_001", "doc_002"]


def test_query_supported() -> None:
    with build_client(llm=ScriptedLLM(GOOD)) as client:
        r = client.post("/query", json={"question": "Can either party terminate for convenience?", "document_ids": ["doc_001"]})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "supported" and body["resolved_citations"]["EVIDENCE_01"]["document_name"] == "sample_msa.pdf"


def test_query_abstains_on_weak_evidence() -> None:
    weak = [make_hit(1, make_chunk(), -3.7)]
    with build_client(hits=weak) as client:
        body = client.post("/query", json={"question": "What is the warranty period?"}).json()
    assert body["status"] == "abstained" and body["claims"] == [] and "insufficient_evidence" in body["abstention_reason"]


def test_query_validation_and_unknown_documents() -> None:
    with build_client() as client:
        assert client.post("/query", json={"question": "hi"}).status_code == 422
        r = client.post("/query", json={"question": "terminate?", "document_ids": ["nope"]})
        assert r.status_code == 404 and "nope" in r.json()["detail"]


def test_llm_failure_is_502() -> None:
    with build_client(llm=FailingLLM()) as client:
        r = client.post("/query", json={"question": "Can either party terminate?"})
    assert r.status_code == 502 and "upstream timeout" in r.json()["detail"]


def test_compare_success_matches_contract_2() -> None:
    with build_client(llm=ScriptedLLM(GOOD_COMPARE)) as client:
        r = client.post("/compare", json={"document_id_a": "doc_001", "document_id_b": "doc_002", "clause_type": "termination_notice"})
    assert r.status_code == 200
    body = r.json()
    assert list(body) == ["clause_type", "contract_a", "contract_b", "resolved_citations", "relationship", "summary"]
    assert body["relationship"] == "conditional_conflict"
    assert body["contract_b"]["exceptions"] == ["material_breach"]


def test_compare_defaults_clause_type_and_validates_inputs() -> None:
    with build_client(llm=ScriptedLLM(GOOD_COMPARE)) as client:
        ok = client.post("/compare", json={"document_id_a": "doc_001", "document_id_b": "doc_002"})
        assert ok.status_code == 200 and ok.json()["clause_type"] == "termination_notice"
        same = client.post("/compare", json={"document_id_a": "doc_001", "document_id_b": "doc_001"})
        assert same.status_code == 422
        bad_type = client.post("/compare", json={"document_id_a": "doc_001", "document_id_b": "doc_002", "clause_type": "indemnity"})
        assert bad_type.status_code == 422 and "termination_notice" in bad_type.json()["detail"]
        missing = client.post("/compare", json={"document_id_a": "doc_001", "document_id_b": "doc_999"})
        assert missing.status_code == 404


def test_compare_abstention_is_422_with_structured_detail() -> None:
    with build_client(llm=ScriptedLLM({**GOOD_COMPARE, "contract_a": {**GOOD_COMPARE["contract_a"], "notice_period_days": 99}})) as client:
        r = client.post("/compare", json={"document_id_a": "doc_001", "document_id_b": "doc_002"})
    detail = r.json()["detail"]
    assert r.status_code == 422 and detail["status"] == "abstained" and detail["clause_type"] == "termination_notice"
    assert "notice_period_not_in_quote:99" in detail["abstention_reason"]


def test_upload_runs_ingestion_in_background_and_reports_status() -> None:
    with build_client() as client:
        r = client.post("/documents", files={"file": ("contract.pdf", PDF, "application/pdf")}, data={"document_id": "doc_777"})
        assert r.status_code == 202
        body = r.json()
        assert body["document_id"] == "doc_777" and body["status"] == "processing" and body["filename"] == "contract.pdf"
        status = client.get("/documents/doc_777").json()
    assert status["status"] == "completed" and status["chunk_count"] == 18 and status["page_count"] == 3


def test_upload_default_document_id_is_content_derived() -> None:
    with build_client() as client:
        body = client.post("/documents", files={"file": ("contract.pdf", PDF, "application/pdf")}).json()
    assert body["document_id"].startswith("doc_") and len(body["document_id"]) == 16


def test_failed_ingestion_is_reported_and_temp_files_are_removed() -> None:
    seen: list[Path] = []

    async def boom(path: Path, document_id: str, force: bool) -> IngestResult:
        seen.append(path)
        raise RuntimeError("no text layer")

    with build_client(runner=boom) as client:
        client.post("/documents", files={"file": ("contract.pdf", PDF, "application/pdf")}, data={"document_id": "doc_bad"})
        status = client.get("/documents/doc_bad").json()
    assert status["status"] == "failed" and "no text layer" in status["error"]
    assert seen and not seen[0].exists() and not seen[0].parent.exists()


def test_upload_rejections() -> None:
    with build_client(settings=make_settings(max_upload_mb=1)) as client:
        assert client.post("/documents", files={"file": ("a.pdf", b"hello world", "application/pdf")}).status_code == 415
        big = b"%PDF-" + b"0" * (2 * 1024 * 1024)
        assert client.post("/documents", files={"file": ("a.pdf", big, "application/pdf")}).status_code == 413
        r = client.post("/documents", files={"file": ("a.pdf", PDF, "application/pdf")}, data={"document_id": "bad id!"})
        assert r.status_code == 422


def test_unknown_document_status_404() -> None:
    with build_client() as client:
        assert client.get("/documents/ghost").status_code == 404
