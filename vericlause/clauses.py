"""Clause-type registry and deterministic checks for structured clause comparison (Contract #2)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from .citations import EvidenceItem, locate_quote, normalize_text
from .schemas import ApplicablePartyT, ContractClause, RelationshipT


class ClauseTypeSpec(BaseModel):
    name: str
    #: Query sent to the hybrid retriever for each contract.
    retrieval_query: str
    description: str


#: Add an entry here to support another notice-style clause type (same ContractClause shape).
CLAUSE_TYPES: dict[str, ClauseTypeSpec] = {
    "termination_notice": ClauseTypeSpec(
        name="termination_notice",
        retrieval_query="termination notice period written notice to terminate this agreement",
        description="Who may terminate, under what condition, how many days' notice, and any exceptions.",
    )
}


class LLMClauseExtraction(BaseModel):
    evidence_id: str = ""
    applicable_party: str = "unspecified"
    notice_period_days: int | None = None
    condition: str = ""
    exceptions: list[str] = Field(default_factory=list)
    supporting_quote: str = ""


class LLMComparison(BaseModel):
    contract_a: LLMClauseExtraction | None = None
    contract_b: LLMClauseExtraction | None = None
    summary: str | None = None
    abstain_reason: str | None = None


# ------------------------------------------------------------------ day-count grounding

_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_QUALIFIERS = frozenset({"calendar", "business", "working", "consecutive", "clear"})
_TOKEN_RE = re.compile(r"\(\s*\d+\s*\)|\d+|[a-z]+")


def _is_number_word(word: str) -> bool:
    return word in _UNITS or word in _TENS or word in {"hundred", "and"}


def _parse_number_words(words: list[str]) -> int | None:
    total = 0
    seen = False
    for word in words:
        if word == "and":
            continue
        if word in _UNITS:
            total += _UNITS[word]
        elif word in _TENS:
            total += _TENS[word]
        elif word == "hundred":
            total = (total or 1) * 100
        else:
            return None
        seen = True
    return total if seen else None


def day_counts(text: str) -> set[int]:
    """All integers expressed as a number of days in ``text`` ("thirty (30) days", "60-day", "ninety days")."""
    tokens = _TOKEN_RE.findall(normalize_text(text).lower().replace("-", " "))
    found: set[int] = set()
    for i, token in enumerate(tokens):
        if token not in {"day", "days"}:
            continue
        j = i - 1
        while j >= 0 and tokens[j] in _QUALIFIERS:
            j -= 1
        if j < 0:
            continue
        if tokens[j].startswith("("):
            found.add(int(tokens[j].strip("() ")))
        elif tokens[j].isdigit():
            found.add(int(tokens[j]))
        else:
            words: list[str] = []
            k = j
            while k >= 0 and _is_number_word(tokens[k]):
                words.append(tokens[k])
                k -= 1
            value = _parse_number_words(list(reversed(words)))
            if value is not None:
                found.add(value)
    return found


# ------------------------------------------------------------------ lexical guards

BOTH_TERMS = (
    "either party", "each party", "any party", "both parties", "the parties", "either of the parties",
    "each of the parties", "either of them",
)
VENDOR_TERMS = ("supplier", "vendor", "provider", "contractor", "consultant", "licensor", "seller")
CUSTOMER_TERMS = ("customer", "client", "buyer", "purchaser", "licensee", "subscriber")


def party_consistent(party: str, quote: str) -> bool:
    """Cheap lexical sanity check that the claimed party scope is at least compatible with the quote."""
    q = normalize_text(quote).lower()
    has_both = any(t in q for t in BOTH_TERMS)
    has_vendor = any(t in q for t in VENDOR_TERMS)
    has_customer = any(t in q for t in CUSTOMER_TERMS)
    if party == "unspecified":
        return True
    if party == "both":
        return has_both or (has_vendor and has_customer)
    if party == "vendor_only":
        return has_vendor and not has_both
    if party == "customer_only":
        return has_customer and not has_both
    return False


def to_snake(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def exception_grounded(label: str, text: str) -> bool:
    """Every word of an exception label (5-char prefix match, so insolvent ~ insolvency) must occur in the text."""
    haystack = normalize_text(text).lower()
    words = [w for w in label.split("_") if len(w) >= 3]
    return bool(words) and all(w[:5] in haystack for w in words)


def verify_extraction(
    ext: LLMClauseExtraction,
    evidence: Mapping[str, EvidenceItem],
    *,
    contract: Literal["A", "B"],
    min_quote_words: int,
) -> tuple[ContractClause | None, str | None]:
    item = evidence.get(ext.evidence_id)
    if item is None or item.contract != contract:
        return None, "unknown_evidence_id"
    quote = ext.supporting_quote.strip()
    if len(normalize_text(quote).split()) < min_quote_words:
        return None, "quote_too_short"
    span = locate_quote(quote, item.content)
    if span is None:
        return None, "quote_not_found"
    exact_quote = item.content[span[0] : span[1]]

    if ext.notice_period_days is not None and ext.notice_period_days not in day_counts(exact_quote):
        return None, f"notice_period_not_in_quote:{ext.notice_period_days}"
    if ext.applicable_party not in ("both", "vendor_only", "customer_only", "unspecified"):
        return None, "invalid_applicable_party"
    if not party_consistent(ext.applicable_party, exact_quote):
        return None, f"party_inconsistent_with_quote:{ext.applicable_party}"

    condition = to_snake(ext.condition)
    exceptions = list(dict.fromkeys(to_snake(e) for e in ext.exceptions if to_snake(e)))
    chunk_text = item.content + " " + " ".join(item.section_path)
    for label in exceptions:
        if not exception_grounded(label, chunk_text):
            return None, f"ungrounded_exception:{label}"
    try:
        clause = ContractClause(
            document_id=item.document_id,
            evidence_id=item.evidence_id,
            applicable_party=ext.applicable_party,  # type: ignore[arg-type]
            notice_period_days=ext.notice_period_days,
            condition=condition,
            exceptions=exceptions,
        )
    except ValidationError:
        return None, "invalid_fields"
    return clause, None


# ------------------------------------------------------------------ relationship & summary

def classify_relationship(a: ContractClause, b: ContractClause) -> RelationshipT:
    """Rule-based (never LLM-decided) relationship between two extracted clauses."""
    if a.condition != b.condition:
        return "not_comparable"
    party_diff = a.applicable_party != b.applicable_party
    days_diff = a.notice_period_days != b.notice_period_days
    exc_diff = set(a.exceptions) != set(b.exceptions)
    if not (party_diff or days_diff or exc_diff):
        return "equivalent"
    if {a.applicable_party, b.applicable_party} == {"vendor_only", "customer_only"}:
        return "direct_conflict"
    if party_diff:
        return "conditional_conflict"
    return "minor_variation"


_PARTY_PHRASE: dict[str, str] = {
    "both": "either party",
    "vendor_only": "only the vendor",
    "customer_only": "only the customer",
    "unspecified": "a party",
}
_ACTION_PHRASE: dict[str, str] = {
    "termination_for_convenience": "terminate for convenience",
    "termination_for_cause": "terminate for cause",
    "non_renewal": "decline renewal",
}


def _describe(label: str, clause: ContractClause) -> str:
    party = _PARTY_PHRASE[clause.applicable_party]
    action = _ACTION_PHRASE.get(clause.condition, clause.condition.replace("_", " "))
    notice = (
        f" with {clause.notice_period_days} days' notice"
        if clause.notice_period_days is not None
        else " with no notice period stated"
    )
    exceptions = (
        f", subject to exceptions ({', '.join(e.replace('_', ' ') for e in clause.exceptions)})"
        if clause.exceptions
        else ""
    )
    return f"Contract {label} allows {party} to {action}{notice}{exceptions}"


def template_summary(a: ContractClause, b: ContractClause) -> str:
    """Fully deterministic summary built only from verified fields."""
    joiner = "and" if classify_relationship(a, b) == "equivalent" else "whereas"
    return f"{_describe('A', a)}, {joiner} {_describe('B', b)}."


def summary_is_grounded(summary: str, a: ContractClause, b: ContractClause) -> bool:
    """Accept an LLM-written summary only if it adds no numbers beyond the verified notice periods."""
    text = summary.strip()
    if not 20 <= len(text) <= 600:
        return False
    allowed = {str(c.notice_period_days) for c in (a, b) if c.notice_period_days is not None}
    return all(tok in allowed for tok in re.findall(r"\d+(?:[.,]\d+)*", text))
