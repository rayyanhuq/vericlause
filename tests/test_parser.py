from __future__ import annotations

import re
from pathlib import Path

import pytest

from scripts.make_sample_contract import build_sample_contract
from vericlause.models import ChunkRecord
from vericlause.parser import NoTextLayerError, ParserConfig, parse_pdf_bytes, parse_pdf_file


@pytest.fixture(scope="module")
def parsed(tmp_path_factory: pytest.TempPathFactory):
    pdf = build_sample_contract(tmp_path_factory.mktemp("pdf") / "sample.pdf")
    return parse_pdf_file(pdf, document_id="doc_001")


def test_offset_invariant_and_contract(parsed) -> None:
    assert len(parsed.doc_sha256) == 64
    for chunk in parsed.chunks:
        assert parsed.full_text[chunk.char_start : chunk.char_end] == chunk.content
        ChunkRecord.model_validate(chunk.model_dump())  # round-trips through the contract


def test_chunk_ids_sequential_and_unique(parsed) -> None:
    ids = [c.chunk_id for c in parsed.chunks]
    assert len(set(ids)) == len(ids)
    assert ids[0] == "doc_001_chk_001"
    assert ids == sorted(ids)


def test_section_paths(parsed) -> None:
    by_clause = {c.section_path[-1].split(" ")[0]: c for c in parsed.chunks}
    c22 = by_clause["2.2"]
    assert c22.section_path == ["ARTICLE 2. TERM AND TERMINATION", "2.2 Termination for Convenience"]
    assert c22.content.startswith("2.2 Termination for Convenience. Either party may terminate")
    assert by_clause["6.1"].section_path[0] == "ARTICLE 6. GENERAL"
    assert by_clause["5.2"].section_path[-1] == "5.2 Exclusion of Consequential Damages"


def test_headers_footers_removed(parsed) -> None:
    assert "MASTER SERVICES AGREEMENT - CONFIDENTIAL" not in parsed.full_text
    assert not re.search(r"Page \d+ of \d+", parsed.full_text)


def test_cross_page_chunk_has_box_per_page(parsed) -> None:
    crossing = [c for c in parsed.chunks if c.page_end > c.page_start]
    assert crossing, "sample contract should contain a clause spanning a page break"
    for chunk in crossing:
        pages = [b.page for b in chunk.bounding_boxes]
        assert pages == list(range(chunk.page_start, chunk.page_end + 1))
        for box in chunk.bounding_boxes:
            assert 0 <= box.x0 < box.x1 <= 595 and 0 <= box.y0 < box.y1 <= 842


def test_oversized_clause_is_split_with_same_path(tmp_path: Path) -> None:
    from scripts.make_sample_contract import CONTRACT, Para
    import scripts.make_sample_contract as sample

    original = list(sample.CONTRACT)
    try:
        long_text = "7.1 Services Levels. " + " ".join(
            f"The Supplier shall meet service level objective number {i} described herein." for i in range(1, 40)
        )
        sample.CONTRACT.append(Para("ARTICLE 7. SERVICE LEVELS", "article"))
        sample.CONTRACT.append(Para(long_text))
        pdf = sample.build_sample_contract(tmp_path / "long.pdf")
    finally:
        sample.CONTRACT[:] = original
    parsed = parse_pdf_file(pdf, document_id="doc_long", config=ParserConfig(max_chunk_chars=600))
    pieces = [c for c in parsed.chunks if c.section_path[-1] == "7.1 Services Levels"]
    assert len(pieces) >= 3
    assert all(len(p.content) <= 600 * 1.3 for p in pieces)
    assert all(p.section_path == pieces[0].section_path for p in pieces)
    for a, b in zip(pieces, pieces[1:]):
        assert a.char_end <= b.char_start


def test_rejects_pdf_without_text_layer() -> None:
    import pymupdf

    doc = pymupdf.open()
    doc.new_page()
    with pytest.raises(NoTextLayerError):
        parse_pdf_bytes(doc.tobytes(), document_id="doc_blank")
