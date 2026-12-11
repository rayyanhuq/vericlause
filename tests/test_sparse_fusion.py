from __future__ import annotations

import pytest

from vericlause.fusion import reciprocal_rank_fusion
from vericlause.sparse import SparseIndex, tokenize


def test_tokenizer_preserves_clause_numbers() -> None:
    tokens = tokenize("See Section 8.2.1 and clause 2.2, subject to 1,000,000.00 USD.")
    assert "8.2.1" in tokens
    assert "2.2" in tokens
    assert "1,000,000.00" in tokens
    assert "8" not in tokens


def test_tokenizer_keeps_legal_modals_and_hyphenates() -> None:
    tokens = tokenize("The Supplier shall NOT be liable; non-compete applies.")
    assert {"shall", "not", "liable", "non-compete", "supplier"} <= set(tokens)
    assert "the" not in tokens


def test_sparse_index_prefers_exact_clause_number() -> None:
    ids = ["a", "b", "c"]
    texts = [
        "2.2 Termination for Convenience. Either party may terminate on thirty days notice.",
        "2.3 Termination for Cause. Either party may terminate for uncured breach.",
        "3.2 Late Payment. Interest accrues monthly.",
    ]
    index = SparseIndex(ids, texts)
    hits = index.search("clause 2.2 termination", top_k=3)
    assert hits[0].chunk_id == "a"
    assert all(h.score > 0 for h in hits)


def test_sparse_index_empty_and_no_match() -> None:
    assert SparseIndex([], []).search("anything", 5) == []
    index = SparseIndex(["a", "b", "c"], ["alpha beta", "gamma delta", "epsilon zeta"])
    assert index.search("unrelated", 5) == []
    assert index.search("the of and", 5) == []


def test_rrf_math_and_determinism() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["c"] == pytest.approx(1 / 63)
    assert [i for i, _ in fused][:2] == ["a", "b"]  # tie broken by best rank then id
    assert [i for i, _ in fused][2:] == ["c", "d"]


def test_rrf_ignores_duplicates_within_a_list() -> None:
    fused = dict(reciprocal_rank_fusion([["a", "a", "b"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62)


def test_rrf_rejects_bad_k() -> None:
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=0)
