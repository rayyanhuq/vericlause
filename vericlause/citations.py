"""Deterministic citation verification: every claim must be traceable to verbatim evidence text."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping

from pydantic import BaseModel, Field

from .models import BoundingBox
from .schemas import Claim

_PUNCT_MAP = str.maketrans(
    {
        "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
        "\u201c": '"', "\u201d": '"', "\u201e": '"',
        "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-",
    }
)


class EvidenceItem(BaseModel):
    """One numbered evidence block shown to the LLM and later used to verify its output."""

    evidence_id: str
    document_id: str
    document_name: str
    section_path: list[str]
    content: str
    #: ``A`` / ``B`` for /compare evidence, ``None`` for /query evidence.
    contract: str | None = None
    rerank_score: float = 0.0
    rerank_logit: float = 0.0
    page_start: int = Field(default=1, ge=1)
    bounding_boxes: list[BoundingBox] = Field(default_factory=list)


class LLMClaim(BaseModel):
    statement: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    supporting_quote: str = ""


def normalize_with_map(text: str) -> tuple[str, list[int]]:
    """NFKC-normalize, unify quotes/dashes, collapse whitespace; map each output char to its source index."""
    out: list[str] = []
    index: list[int] = []
    pending_space = False
    for i, ch in enumerate(text):
        for c in unicodedata.normalize("NFKC", ch).translate(_PUNCT_MAP):
            if c.isspace():
                pending_space = bool(out)
                continue
            if pending_space:
                out.append(" ")
                index.append(i)
                pending_space = False
            out.append(c)
            index.append(i)
    return "".join(out), index


def normalize_text(text: str) -> str:
    return normalize_with_map(text)[0]


def locate_quote(quote: str, content: str) -> tuple[int, int] | None:
    """Return ``(start, end)`` of ``quote`` inside ``content`` (original offsets) or ``None``.

    Matching is exact (case-sensitive) after whitespace / typographic-quote / dash normalization.
    """
    needle = normalize_text(quote)
    if not needle:
        return None
    haystack, index = normalize_with_map(content)
    pos = haystack.find(needle)
    if pos < 0:
        return None
    return index[pos], index[pos + len(needle) - 1] + 1


_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")


def number_tokens(text: str) -> list[str]:
    return [t.rstrip(".,") for t in _NUMBER_RE.findall(normalize_text(text))]


def number_grounded(token: str, text: str) -> bool:
    pattern = rf"(?<![\d.,]){re.escape(token)}(?!\d)"
    return re.search(pattern, normalize_text(text)) is not None


def grounding_text(item: EvidenceItem) -> str:
    return item.content + " " + " ".join(item.section_path)


def verify_claim(
    claim: LLMClaim,
    evidence: Mapping[str, EvidenceItem],
    *,
    min_quote_words: int,
    verify_numbers: bool,
) -> tuple[Claim | None, str | None]:
    """Return ``(verified_claim, None)`` or ``(None, rejection_reason)``.

    Guarantees for an accepted claim: (1) all cited ids exist in the evidence set, (2) the quote occurs
    verbatim in at least one cited chunk, (3) ``evidence_ids`` lists only chunks that really contain
    the quote, (4) every number in the statement appears in the supporting evidence.
    """
    statement = claim.statement.strip()
    if not statement:
        return None, "empty_statement"
    ids = list(dict.fromkeys(claim.evidence_ids))
    if not ids:
        return None, "no_evidence_ids"
    if any(i not in evidence for i in ids):
        return None, "unknown_evidence_id"
    quote = claim.supporting_quote.strip()
    if len(normalize_text(quote).split()) < min_quote_words:
        return None, "quote_too_short"

    supporting: list[str] = []
    exact_quote: str | None = None
    for evidence_id in ids:
        span = locate_quote(quote, evidence[evidence_id].content)
        if span is not None:
            supporting.append(evidence_id)
            if exact_quote is None:
                exact_quote = evidence[evidence_id].content[span[0] : span[1]]
    if not supporting or exact_quote is None:
        return None, "quote_not_found"

    if verify_numbers:
        for token in number_tokens(statement):
            if not any(number_grounded(token, grounding_text(evidence[i])) for i in supporting):
                return None, f"ungrounded_number:{token}"
    return Claim(statement=statement, evidence_ids=supporting, supporting_quote=exact_quote), None
