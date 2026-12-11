"""Legal-aware tokenization and an in-memory BM25Okapi index."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from rank_bm25 import BM25Okapi

# Order matters: dotted clause numbers and grouped numbers must win over the generic word rule,
# otherwise "8.2.1" would be shredded into "8", "2", "1" and clause references would be useless.
_TOKEN_RE: Final[re.Pattern[str]] = re.compile(
    r"""
    \d+(?:\.\d+)+                 # dotted clause numbers / decimals: 2.2, 8.2.1, 1.5
  | \d{1,3}(?:,\d{3})+(?:\.\d+)?  # grouped numbers: 1,000,000.00
  | \w+(?:[-'’]\w+)*              # words incl. hyphenated / apostrophised forms
    """,
    re.VERBOSE | re.UNICODE,
)

# Deliberately tiny: legal modals and negations (shall, may, not, no, unless, ...) carry meaning.
_STOPWORDS: Final[frozenset[str]] = frozenset(
    {"the", "a", "an", "of", "to", "and", "or", "in", "on", "for", "by", "is", "are", "be",
     "as", "at", "with", "that", "this", "these", "those", "it", "its"}
)


def tokenize(text: str) -> list[str]:
    """Lower-case, keep dotted clause numbers intact, drop a minimal stopword set."""
    return [t for t in (m.group(0).lower() for m in _TOKEN_RE.finditer(text)) if t not in _STOPWORDS]


@dataclass(frozen=True, slots=True)
class SparseHit:
    chunk_id: str
    score: float


class SparseIndex:
    """BM25Okapi over pre-tokenized chunk texts. Immutable once built."""

    def __init__(self, chunk_ids: Sequence[str], texts: Sequence[str]) -> None:
        if len(chunk_ids) != len(texts):
            raise ValueError("chunk_ids and texts must have equal length")
        self._ids: list[str] = list(chunk_ids)
        corpus = [tokenize(t) for t in texts]
        self._bm25: BM25Okapi | None = BM25Okapi(corpus) if corpus and any(corpus) else None

    def __len__(self) -> int:
        return len(self._ids)

    def search(self, query: str, top_k: int) -> list[SparseHit]:
        """Top-``top_k`` chunks by BM25 score. Zero/negative-scoring chunks are never returned."""
        if self._bm25 is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = np.asarray(self._bm25.get_scores(tokens), dtype=np.float64)
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [SparseHit(self._ids[i], float(scores[i])) for i in order if scores[i] > 0.0]
