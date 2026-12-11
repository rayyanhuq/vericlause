from __future__ import annotations

import asyncio

import pytest

from tests.helpers import CONTENT_A, CONTENT_B, ExplodingLLM, FakeCatalog, ScriptedLLM, StubRetriever, make_chunk, make_hit, make_settings
from vericlause.clauses import classify_relationship, summary_is_grounded, template_summary
from vericlause.llm import MockLLM
from vericlause.qa import ComparisonAbstained, QAService
from vericlause.schemas import CompareResponse, ContractClause

QUOTE_B = "Only the Supplier may terminate this Agreement for convenience upon sixty (60) days prior written notice to the Customer"
QUOTE_A = "Either party may terminate this Agreement upon thirty (30) days prior written notice"

GOOD_COMPARE = {
    "contract_a": {"evidence_id": "EVIDENCE_A1", "applicable_party": "both", "notice_period_days": 30,
                   "condition": "termination_for_convenience", "exceptions": [], "supporting_quote": QUOTE_A},
    "contract_b": {"evidence_id": "EVIDENCE_B1", "applicable_party": "vendor_only", "notice_period_days": 60,
                   "condition": "Termination for Convenience", "exceptions": ["material_breach"], "supporting_quote": QUOTE_B},
    "summary": "Contract A allows either party to terminate with 30 days' notice, whereas Contract B restricts convenience termination to the vendor with a 60-day notice period.",
    "abstain_reason": None,
}


def retriever(logit_a: float = 4.2, logit_b: float = 3.9) -> StubRetriever:
    a = make_chunk("doc_001", 1, CONTENT_A)
    b = make_chunk("doc_002", 1, CONTENT_B, path=["ARTICLE 8. TERMINATION", "8.1 Termination for Convenience"])
    return StubRetriever([], by_doc={"doc_001": [make_hit(1, a, logit_a)], "doc_002": [make_hit(1, b, logit_b)]})


def svc(llm, **kw) -> QAService:
    return QAService(kw.pop("retriever", retriever()), FakeCatalog(), llm, make_settings())


def run(coro):
    return asyncio.run(coro)


def test_contract_2_shape_and_values() -> None:
    resp = run(svc(ScriptedLLM(GOOD_COMPARE)).compare("doc_001", "doc_002", "termination_notice"))
    data = resp.model_dump(mode="json")
    assert list(data) == ["clause_type", "contract_a", "contract_b", "resolved_citations", "relationship", "summary"]
    assert data["contract_a"] == {
        "document_id": "doc_001", "evidence_id": "EVIDENCE_A1", "applicable_party": "both",
        "notice_period_days": 30, "condition": "termination_for_convenience", "exceptions": [],
    }
    assert data["contract_b"]["applicable_party"] == "vendor_only"
    assert data["contract_b"]["condition"] == "termination_for_convenience"
    assert data["contract_b"]["exceptions"] == ["material_breach"]
    assert set(data["resolved_citations"]) == {"EVIDENCE_A1", "EVIDENCE_B1"}
    assert data["resolved_citations"]["EVIDENCE_B1"]["document_name"] == "vendor_msa.pdf"
    assert data["relationship"] == "conditional_conflict"
    assert data["summary"] == GOOD_COMPARE["summary"]
    CompareResponse.model_validate(data)


def test_each_contract_is_retrieved_in_its_own_scope() -> None:
    r = retriever()
    run(QAService(r, FakeCatalog(), ScriptedLLM(GOOD_COMPARE), make_settings()).compare("doc_001", "doc_002", "termination_notice"))
    assert sorted(tuple(d) for _, d in r.calls) == [("doc_001",), ("doc_002",)]


def test_ungrounded_llm_summary_falls_back_to_template() -> None:
    out = {**GOOD_COMPARE, "summary": "Contract A needs 45 days while Contract B needs 60 days."}
    resp = run(svc(ScriptedLLM(out)).compare("doc_001", "doc_002", "termination_notice"))
    assert "45" not in resp.summary
    assert resp.summary == template_summary(resp.contract_a, resp.contract_b)


def test_hallucinated_notice_period_abstains() -> None:
    out = {**GOOD_COMPARE, "contract_a": {**GOOD_COMPARE["contract_a"], "notice_period_days": 45}}
    with pytest.raises(ComparisonAbstained) as exc:
        run(svc(ScriptedLLM(out)).compare("doc_001", "doc_002", "termination_notice"))
    assert "contract_a: notice_period_not_in_quote:45" in exc.value.reason


def test_fabricated_quote_and_cross_contract_evidence_abstain() -> None:
    fake = {**GOOD_COMPARE, "contract_b": {**GOOD_COMPARE["contract_b"], "supporting_quote": "The Supplier may terminate at any time without notice"}}
    with pytest.raises(ComparisonAbstained, match="contract_b: quote_not_found"):
        run(svc(ScriptedLLM(fake)).compare("doc_001", "doc_002", "termination_notice"))
    crossed = {**GOOD_COMPARE, "contract_b": {**GOOD_COMPARE["contract_b"], "evidence_id": "EVIDENCE_A1"}}
    with pytest.raises(ComparisonAbstained, match="contract_b: unknown_evidence_id"):
        run(svc(ScriptedLLM(crossed)).compare("doc_001", "doc_002", "termination_notice"))


def test_ungrounded_exception_and_party_guards() -> None:
    bad_exc = {**GOOD_COMPARE, "contract_b": {**GOOD_COMPARE["contract_b"], "exceptions": ["force_majeure"]}}
    with pytest.raises(ComparisonAbstained, match="ungrounded_exception:force_majeure"):
        run(svc(ScriptedLLM(bad_exc)).compare("doc_001", "doc_002", "termination_notice"))
    bad_party = {**GOOD_COMPARE, "contract_a": {**GOOD_COMPARE["contract_a"], "applicable_party": "vendor_only"}}
    with pytest.raises(ComparisonAbstained, match="party_inconsistent_with_quote:vendor_only"):
        run(svc(ScriptedLLM(bad_party)).compare("doc_001", "doc_002", "termination_notice"))


def test_abstains_below_threshold_without_calling_llm() -> None:
    with pytest.raises(ComparisonAbstained) as exc:
        run(svc(ExplodingLLM(), retriever=retriever(logit_b=-4.5)).compare("doc_001", "doc_002", "termination_notice"))
    assert "contract B (doc_002)" in exc.value.reason and exc.value.reason.startswith("insufficient_evidence")


def test_model_abstention_when_a_contract_is_null() -> None:
    out = {"contract_a": GOOD_COMPARE["contract_a"], "contract_b": None, "summary": None, "abstain_reason": "no clause in B"}
    with pytest.raises(ComparisonAbstained, match="model_abstained: no clause in B"):
        run(svc(ScriptedLLM(out)).compare("doc_001", "doc_002", "termination_notice"))


def test_mock_llm_end_to_end() -> None:
    resp = run(svc(MockLLM()).compare("doc_001", "doc_002", "termination_notice"))
    assert resp.contract_a.notice_period_days == 30 and resp.contract_b.notice_period_days == 60
    assert resp.contract_a.condition == resp.contract_b.condition == "termination_for_convenience"
    assert resp.relationship in {"minor_variation", "conditional_conflict"}


def test_unsupported_clause_type() -> None:
    with pytest.raises(ValueError):
        run(svc(ScriptedLLM(GOOD_COMPARE)).compare("doc_001", "doc_002", "indemnity"))


def clause(party="both", days=30, cond="termination_for_convenience", exc=()) -> ContractClause:
    return ContractClause(document_id="d", evidence_id="E", applicable_party=party, notice_period_days=days, condition=cond, exceptions=list(exc))


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (clause(), clause(), "equivalent"),
        (clause(), clause(days=60), "minor_variation"),
        (clause(), clause(exc=["material_breach"]), "minor_variation"),
        (clause(), clause("vendor_only", 60, exc=["material_breach"]), "conditional_conflict"),
        (clause("vendor_only"), clause("customer_only"), "direct_conflict"),
        (clause(), clause(cond="termination_for_cause"), "not_comparable"),
        (clause(days=None), clause(days=30), "minor_variation"),
    ],
)
def test_relationship_rules(a, b, expected) -> None:
    assert classify_relationship(a, b) == expected


def test_summary_guard_and_template() -> None:
    a, b = clause(), clause("vendor_only", 60, exc=["material_breach"])
    assert summary_is_grounded("Contract A allows 30 days whereas Contract B allows 60 days of notice.", a, b)
    assert not summary_is_grounded("Contract A allows 31 days whereas Contract B allows 60 days.", a, b)
    assert not summary_is_grounded("too short", a, b)
    text = template_summary(a, b)
    assert "either party" in text and "only the vendor" in text and "60 days' notice" in text and "material breach" in text
