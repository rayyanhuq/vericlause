from __future__ import annotations

import asyncio

import pytest

from tests.helpers import (
    CONTENT_A, CONTENT_LATE, QUOTE_A, ExplodingLLM, FakeCatalog, ScriptedLLM, StubRetriever,
    make_chunk, make_hit, make_settings,
)
from vericlause.llm import LLMOutputError, MockLLM
from vericlause.qa import QAService
from vericlause.schemas import QueryResponse


def service(hits, llm, **settings):
    return QAService(StubRetriever(hits), FakeCatalog(), llm, make_settings(**settings))


def run(coro):
    return asyncio.run(coro)


GOOD = {
    "abstain": False,
    "abstain_reason": None,
    "claims": [
        {
            "statement": "Either party can terminate the agreement for convenience with 30 days' written notice.",
            "evidence_ids": ["EVIDENCE_01"],
            "supporting_quote": QUOTE_A,
        }
    ],
}


def test_supported_matches_contract_1_shape() -> None:
    hits = [make_hit(1, make_chunk(), 4.208), make_hit(2, make_chunk(n=2, content=CONTENT_LATE, path=["x", "3.2 Late Payment"]), -4.0)]
    resp = run(service(hits, ScriptedLLM(GOOD)).answer("Can either party terminate for convenience?"))
    data = resp.model_dump(mode="json")
    assert list(data) == ["status", "abstention_reason", "claims", "resolved_citations", "telemetry"]
    assert data["status"] == "supported" and data["abstention_reason"] is None
    assert data["claims"][0]["evidence_ids"] == ["EVIDENCE_01"]
    assert data["claims"][0]["supporting_quote"] == QUOTE_A
    citation = data["resolved_citations"]["EVIDENCE_01"]
    assert list(citation) == [
        "document_id", "document_name", "section_path", "page", "bounding_boxes", "rerank_score", "rerank_logit"
    ]
    assert citation["document_name"] == "sample_msa.pdf" and citation["rerank_logit"] == 4.208
    assert citation["rerank_score"] == 0.9854 or citation["rerank_score"] == 0.9853
    assert data["telemetry"]["retrieval_ms"] == 38 and data["telemetry"]["rerank_ms"] == 112
    assert isinstance(data["telemetry"]["generation_ms"], int)
    QueryResponse.model_validate(data)


def test_only_evidence_above_threshold_reaches_the_llm() -> None:
    hits = [make_hit(1, make_chunk(), 4.2), make_hit(2, make_chunk(n=2, content=CONTENT_LATE), -4.0)]
    llm = ScriptedLLM(GOOD)
    run(service(hits, llm).answer("q?? terminate"))
    assert [e.evidence_id for e in llm.requests[0].evidence] == ["EVIDENCE_01"]


def test_abstains_below_threshold_without_calling_llm() -> None:
    resp = run(service([make_hit(1, make_chunk(), -3.5)], ExplodingLLM()).answer("What is the warranty period?"))
    assert resp.status == "abstained" and resp.claims == [] and resp.resolved_citations == {}
    assert resp.abstention_reason and resp.abstention_reason.startswith("insufficient_evidence")
    assert "-3.500" in resp.abstention_reason
    assert resp.telemetry.generation_ms == 0 and resp.telemetry.retrieval_ms == 38


def test_abstains_with_no_hits() -> None:
    resp = run(service([], ExplodingLLM()).answer("anything at all"))
    assert resp.status == "abstained" and resp.abstention_reason.startswith("no_relevant_evidence")  # type: ignore[union-attr]


def test_threshold_is_configurable_and_inclusive() -> None:
    resp = run(service([make_hit(1, make_chunk(), 1.64)], ScriptedLLM(GOOD), abstain_logit_threshold=1.64).answer("terminate?"))
    assert resp.status == "supported"
    resp = run(service([make_hit(1, make_chunk(), 1.63)], ExplodingLLM(), abstain_logit_threshold=1.64).answer("terminate?"))
    assert resp.status == "abstained"


def test_hallucinated_quote_is_never_returned() -> None:
    bad = {"abstain": False, "claims": [{"statement": "Notice is 90 days.", "evidence_ids": ["EVIDENCE_01"],
                                          "supporting_quote": "Either party may terminate upon ninety (90) days notice"}]}
    resp = run(service([make_hit(1, make_chunk(), 4.0)], ScriptedLLM(bad)).answer("notice period?"))
    assert resp.status == "abstained" and resp.claims == []
    assert resp.abstention_reason.startswith("no_verifiable_claims") and "quote_not_found" in resp.abstention_reason  # type: ignore[union-attr]


def test_mixed_claims_are_partially_supported_and_citations_cover_only_survivors() -> None:
    mixed = {"abstain": False, "claims": [GOOD["claims"][0],
             {"statement": "There is a penalty fee.", "evidence_ids": ["EVIDENCE_01"], "supporting_quote": "a penalty of five percent applies on exit"}]}
    resp = run(service([make_hit(1, make_chunk(), 4.0)], ScriptedLLM(mixed)).answer("terminate?"))
    assert resp.status == "partially_supported" and len(resp.claims) == 1
    assert list(resp.resolved_citations) == ["EVIDENCE_01"]


def test_model_abstention_passes_through() -> None:
    out = {"abstain": True, "abstain_reason": "the clauses do not mention warranties", "claims": []}
    resp = run(service([make_hit(1, make_chunk(), 4.0)], ScriptedLLM(out)).answer("warranty?"))
    assert resp.status == "abstained" and resp.abstention_reason == "model_abstained: the clauses do not mention warranties"


def test_malformed_json_is_retried_once() -> None:
    llm = ScriptedLLM("sorry, here you go: not json", GOOD)
    resp = run(service([make_hit(1, make_chunk(), 4.0)], llm).answer("terminate?"))
    assert resp.status == "supported" and len(llm.requests) == 2


def test_malformed_json_twice_raises() -> None:
    with pytest.raises(LLMOutputError):
        run(service([make_hit(1, make_chunk(), 4.0)], ScriptedLLM("nope")).answer("terminate?"))


def test_mock_llm_is_deterministic_and_verifiable() -> None:
    hits = [make_hit(1, make_chunk(), 4.0)]
    first = run(service(hits, MockLLM()).answer("terminate?"))
    second = run(service(hits, MockLLM()).answer("terminate?"))
    assert first.status == "supported"
    assert first.claims == second.claims
    assert first.claims[0].supporting_quote in CONTENT_A
