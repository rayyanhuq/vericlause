from __future__ import annotations

import pytest

from tests.helpers import CONTENT_A, QUOTE_A
from vericlause.citations import EvidenceItem, LLMClaim, locate_quote, normalize_with_map, verify_claim
from vericlause.clauses import day_counts


def item(eid: str = "EVIDENCE_01", content: str = CONTENT_A) -> EvidenceItem:
    return EvidenceItem(
        evidence_id=eid, document_id="doc_001", document_name="sample_msa.pdf",
        section_path=["ARTICLE 2. TERM AND TERMINATION", "2.2 Termination for Convenience"], content=content,
    )


def verify(claim: LLMClaim, evidence: dict[str, EvidenceItem], **kw):
    return verify_claim(claim, evidence, min_quote_words=kw.get("min", 4), verify_numbers=kw.get("nums", True))


def test_locate_exact_and_offsets() -> None:
    start, end = locate_quote(QUOTE_A, CONTENT_A)  # type: ignore[misc]
    assert CONTENT_A[start:end] == QUOTE_A


def test_locate_tolerates_whitespace_and_typographic_punctuation() -> None:
    content = "The Supplier\u2019s duties\n\n  include \u201cdelivery\u201d \u2013 on time."
    span = locate_quote('Supplier\'s duties include "delivery" - on time', content)
    assert span is not None and content[span[0]:span[1]].startswith("Supplier")


def test_locate_is_case_sensitive_and_rejects_paraphrase() -> None:
    assert locate_quote(QUOTE_A.lower(), CONTENT_A) is None
    assert locate_quote("Either side can end this Agreement with thirty days notice", CONTENT_A) is None
    assert locate_quote("", CONTENT_A) is None


def test_normalize_map_lengths_match() -> None:
    text, index = normalize_with_map("  a \n\n b  ")
    assert text == "a b" and len(index) == len(text)


def test_valid_claim_returns_exact_source_quote() -> None:
    claim = LLMClaim(
        statement="Either party can terminate with 30 days' written notice.",
        evidence_ids=["EVIDENCE_01"],
        supporting_quote="Either  party may terminate this Agreement\nupon thirty (30) days prior written notice",
    )
    ok, reason = verify(claim, {"EVIDENCE_01": item()})
    assert reason is None and ok is not None
    assert ok.supporting_quote == QUOTE_A  # source text, not the model's whitespace


@pytest.mark.parametrize(
    ("claim", "expected"),
    [
        (LLMClaim(statement="", evidence_ids=["EVIDENCE_01"], supporting_quote=QUOTE_A), "empty_statement"),
        (LLMClaim(statement="x", evidence_ids=[], supporting_quote=QUOTE_A), "no_evidence_ids"),
        (LLMClaim(statement="x", evidence_ids=["EVIDENCE_09"], supporting_quote=QUOTE_A), "unknown_evidence_id"),
        (LLMClaim(statement="x", evidence_ids=["EVIDENCE_01"], supporting_quote="Either party may"), "quote_too_short"),
        (
            LLMClaim(statement="x", evidence_ids=["EVIDENCE_01"], supporting_quote="Either party must terminate within ten days"),
            "quote_not_found",
        ),
    ],
)
def test_rejections(claim: LLMClaim, expected: str) -> None:
    ok, reason = verify(claim, {"EVIDENCE_01": item()})
    assert ok is None and reason == expected


def test_wrong_attribution_is_corrected_to_the_chunk_that_contains_the_quote() -> None:
    other = item("EVIDENCE_02", "9.9 Unrelated. Nothing about termination appears in this particular block at all.")
    claim = LLMClaim(statement="Either party may terminate.", evidence_ids=["EVIDENCE_02", "EVIDENCE_01"], supporting_quote=QUOTE_A)
    ok, _ = verify(claim, {"EVIDENCE_01": item(), "EVIDENCE_02": other})
    assert ok is not None and ok.evidence_ids == ["EVIDENCE_01"]


def test_quote_only_in_uncited_evidence_is_rejected() -> None:
    other = item("EVIDENCE_02", "9.9 Unrelated. Nothing about termination appears in this particular block at all.")
    claim = LLMClaim(statement="Either party may terminate.", evidence_ids=["EVIDENCE_02"], supporting_quote=QUOTE_A)
    ok, reason = verify(claim, {"EVIDENCE_01": item(), "EVIDENCE_02": other})
    assert ok is None and reason == "quote_not_found"


def test_number_guard() -> None:
    good = LLMClaim(statement="Notice is 30 days.", evidence_ids=["EVIDENCE_01"], supporting_quote=QUOTE_A)
    assert verify(good, {"EVIDENCE_01": item()})[0] is not None
    bad = LLMClaim(statement="Notice is 45 days.", evidence_ids=["EVIDENCE_01"], supporting_quote=QUOTE_A)
    assert verify(bad, {"EVIDENCE_01": item()})[1] == "ungrounded_number:45"
    assert verify(bad, {"EVIDENCE_01": item()}, nums=False)[0] is not None
    # "3" must not be satisfied by the "30" in the evidence
    three = LLMClaim(statement="Notice is 3 days.", evidence_ids=["EVIDENCE_01"], supporting_quote=QUOTE_A)
    assert verify(three, {"EVIDENCE_01": item()})[1] == "ungrounded_number:3"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("thirty (30) days prior written notice", {30}),
        ("sixty days", {60}),
        ("a 90-day period", {90}),
        ("one hundred eighty (180) calendar days", {180}),
        ("twenty-one business days", {21}),
        ("two (2) months", set()),
        ("30 days and 60 days", {30, 60}),
    ],
)
def test_day_counts(text: str, expected: set[int]) -> None:
    assert day_counts(text) == expected
