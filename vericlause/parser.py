"""Layout-aware contract parser built on PyMuPDF (native digital PDFs only).

Pipeline
--------
1. Extract text lines with font size / weight / bbox (``page.get_text("dict")``).
2. Drop running headers, footers and page numbers (repeated text in the top/bottom margin bands).
3. Group lines into paragraphs and classify paragraph starts as
   *container headings* (``ARTICLE 2. ...``, ALL-CAPS headings) or *numbered clauses* (``2.2 Caption. ...``).
4. Maintain a section stack to derive ``section_path`` for every paragraph.
5. Assemble a normalized full text and cut it into clause-aligned chunks (splitting oversized
   clauses at sentence boundaries) such that ``full_text[char_start:char_end] == content``.
6. Attach per-page bounding boxes by intersecting chunk character ranges with line character ranges.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Final

import pymupdf
from pydantic import BaseModel, ConfigDict, Field

from .models import BoundingBox, ChunkRecord, ParsedDocument


class ParserError(Exception):
    """Base class for parsing failures."""


class EncryptedPdfError(ParserError):
    """The PDF requires a password."""


class NoTextLayerError(ParserError):
    """The PDF has (almost) no extractable text — likely a scan. OCR is out of scope."""


class ParserConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    max_chunk_chars: int = Field(default=1800, ge=300)
    #: A trailing split piece shorter than this is merged back into its predecessor.
    min_tail_chars: int = Field(default=250, ge=0)
    margin_band_ratio: float = Field(default=0.08, gt=0.0, lt=0.3)
    repeat_page_fraction: float = Field(default=0.5, gt=0.0, le=1.0)
    min_chars_per_page: int = Field(default=25, ge=0)
    max_heading_chars: int = Field(default=100, ge=20)


# --------------------------------------------------------------------------------------
# Internal structures
# --------------------------------------------------------------------------------------

_BBox = tuple[float, float, float, float]


@dataclass(slots=True)
class _Line:
    page: int  # 1-based
    block_id: int  # unique across the document
    block_start: bool
    text: str
    bbox: _BBox
    size: float
    bold: bool
    page_height: float


class _Kind(Enum):
    BODY = "body"
    CONTAINER = "container"  # ARTICLE / ALL-CAPS heading; owns no body text of its own
    CLAUSE = "clause"  # numbered clause start; owns the text that follows until the next clause/container


@dataclass(slots=True)
class _Cls:
    kind: _Kind
    label: str
    rank: int  # 0 for containers, numeric depth (1..n) for clauses
    numbered: bool
    complete: bool


@dataclass(slots=True)
class _Para:
    kind: _Kind
    lines: list[_Line]
    label: str = ""
    rank: int = 0
    numbered: bool = False
    complete: bool = True
    path: tuple[str, ...] = ()
    char_start: int = 0
    char_end: int = 0
    line_spans: list[tuple[_Line, int, int]] = field(default_factory=list)


@dataclass(slots=True)
class _Unit:
    paras: list[_Para]
    path: tuple[str, ...]

    @property
    def start(self) -> int:
        return self.paras[0].char_start

    @property
    def end(self) -> int:
        return self.paras[-1].char_end


# --------------------------------------------------------------------------------------
# Regexes / small helpers
# --------------------------------------------------------------------------------------

_TERMINAL_RE: Final = re.compile(r"[.;:!?][\"”’)\]]*$")
_PAGE_NUMBER_RE: Final = re.compile(
    r"^(?:page\s+)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?$|^[-–—]\s*\d{1,4}\s*[-–—]$", re.IGNORECASE
)
_CONTAINER_RE: Final = re.compile(
    r"^(?P<kw>ARTICLE|SECTION|PART|SCHEDULE|ANNEX|EXHIBIT|APPENDIX|"
    r"Article|Section|Part|Schedule|Annex|Exhibit|Appendix)"
    r"\s+(?P<num>[IVXLCDM]+|\d+|[A-Z])(?!\w)(?!\.\d)(?P<rest>.*)$"
)
_CLAUSE_RE: Final = re.compile(
    r"^(?P<num>\d{1,3}(?:\.\d{1,3}){0,5})(?P<dot>[.)]?)\s+(?P<rest>\S.*)$"
)
_CAPTION_RE: Final = re.compile(r"^(?P<cap>[^.:;]{2,100}?)\s*[.:]\s+\S")
_CAPTION_ONLY_RE: Final = re.compile(r"^[^.:;]{2,100}[.:]?$")
_CAPTION_STOPWORDS: Final = frozenset(
    {"a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on", "or",
     "the", "to", "under", "upon", "with", "without", "per", "vs", "via"}
)
_SPLIT_RE: Final = re.compile(
    r"(?:(?<=[.;:!?])|(?<=[.;:!?][\"”’)]))\s+|\n\n"
)


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "").replace("\u200b", "")
    return re.sub(r"\s+", " ", text).strip()


def _is_terminal(text: str) -> bool:
    return _TERMINAL_RE.search(text) is not None


def _titlecase_ratio(text: str) -> float:
    words = re.findall(r"[A-Za-z][A-Za-z'’\-]*", text)
    significant = [w for w in words if w.lower() not in _CAPTION_STOPWORDS]
    if not significant:
        return 0.0
    return sum(1 for w in significant if w[0].isupper()) / len(significant)


def _extract_caption(rest: str, bold: bool) -> str | None:
    """Return the clause caption ("Termination for Convenience") if ``rest`` starts with one."""
    rest = rest.strip()
    match = _CAPTION_RE.match(rest)
    if match:
        caption = match.group("cap").strip()
    elif _CAPTION_ONLY_RE.match(rest):
        caption = rest.rstrip(".:").strip()
    else:
        return None
    if not caption or not any(c.isalpha() for c in caption) or len(caption.split()) > 10:
        return None
    if bold or _titlecase_ratio(caption) >= 0.6:
        return caption
    return None


def _looks_like_heading(line: _Line, body_size: float, cfg: ParserConfig) -> bool:
    text = line.text
    if len(text) > cfg.max_heading_chars or _is_terminal(text):
        return False
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 3 or len(text.split()) > 12:
        return False
    upper_ratio = sum(1 for c in letters if c.isupper()) / len(letters)
    if upper_ratio >= 0.85:
        return True
    return line.bold and line.size >= body_size * 1.08


def _classify(line: _Line, *, boundary: bool, body_size: float, cfg: ParserConfig) -> _Cls | None:
    """Classify a line that may start a paragraph. Returns ``None`` for plain body text."""
    if not boundary:
        return None
    text = line.text

    container = _CONTAINER_RE.match(text)
    if (
        container
        and len(text) <= cfg.max_heading_chars + 20
        and (container.group("kw").isupper() or line.bold)
    ):
        has_title = bool(container.group("rest").strip(" .:-–—"))
        return _Cls(_Kind.CONTAINER, text, rank=0, numbered=True, complete=has_title)

    clause = _CLAUSE_RE.match(text)
    if clause:
        num = clause.group("num")
        depth = num.count(".") + 1
        rest = clause.group("rest")
        lead = rest[0]
        if (lead.isupper() or lead in "“\"‘'(") and (depth >= 2 or clause.group("dot")):
            caption = _extract_caption(rest, line.bold)
            label = f"{num} {caption}" if caption else num
            return _Cls(_Kind.CLAUSE, label, rank=depth, numbered=True, complete=True)

    if _looks_like_heading(line, body_size, cfg):
        return _Cls(_Kind.CONTAINER, text, rank=0, numbered=False, complete=True)
    return None


# --------------------------------------------------------------------------------------
# Step 1-2: extraction and page furniture removal
# --------------------------------------------------------------------------------------


def _span_is_bold(span: dict[str, object]) -> bool:
    flags = int(span.get("flags", 0))  # type: ignore[call-overload]
    font = str(span.get("font", "")).lower()
    return bool(flags & 16) or "bold" in font or "black" in font or "heavy" in font


def _extract_lines(doc: pymupdf.Document) -> tuple[list[_Line], dict[int, float]]:
    lines: list[_Line] = []
    heights: dict[int, float] = {}
    block_counter = 0
    for page_index in range(doc.page_count):
        page = doc.load_page(page_index)
        page_no = page_index + 1
        heights[page_no] = float(page.rect.height)
        data = page.get_text("dict", sort=True)
        for block in data.get("blocks", []):
            if block.get("type", 0) != 0:
                continue
            block_counter += 1
            first = True
            for raw in block.get("lines", []):
                direction = raw.get("dir", (1.0, 0.0))
                if direction[0] < 0.9 or abs(direction[1]) > 0.2:
                    continue  # rotated text (watermarks, margin stamps)
                spans = [s for s in raw.get("spans", []) if s.get("text")]
                text = _normalize("".join(str(s["text"]) for s in spans))
                if not text:
                    continue
                total = sum(len(str(s["text"])) for s in spans) or 1
                bold_chars = sum(len(str(s["text"])) for s in spans if _span_is_bold(s))
                dominant = max(spans, key=lambda s: len(str(s["text"])))
                x0, y0, x1, y1 = (float(v) for v in raw["bbox"])
                lines.append(
                    _Line(
                        page=page_no,
                        block_id=block_counter,
                        block_start=first,
                        text=text,
                        bbox=(x0, y0, x1, y1),
                        size=float(dominant.get("size", 0.0)),
                        bold=bold_chars >= 0.6 * total,
                        page_height=heights[page_no],
                    )
                )
                first = False
    return lines, heights


def _repeat_key(text: str) -> str:
    return re.sub(r"\d+", "#", text.lower())


def _strip_page_furniture(lines: list[_Line], page_count: int, cfg: ParserConfig) -> list[_Line]:
    band = cfg.margin_band_ratio

    def in_band(line: _Line) -> bool:
        return line.bbox[3] <= line.page_height * band or line.bbox[1] >= line.page_height * (1.0 - band)

    pages_by_key: dict[str, set[int]] = defaultdict(set)
    for line in lines:
        if in_band(line):
            pages_by_key[_repeat_key(line.text)].add(line.page)

    threshold = max(2, math.ceil(page_count * cfg.repeat_page_fraction))
    kept: list[_Line] = []
    for line in lines:
        if in_band(line) and (
            _PAGE_NUMBER_RE.match(line.text) or len(pages_by_key[_repeat_key(line.text)]) >= threshold
        ):
            continue
        kept.append(line)
    return kept


def _body_font_size(lines: list[_Line]) -> float:
    weights: Counter[float] = Counter()
    for line in lines:
        weights[round(line.size * 2) / 2] += len(line.text)
    return weights.most_common(1)[0][0] if weights else 10.0


# --------------------------------------------------------------------------------------
# Step 3: paragraphs
# --------------------------------------------------------------------------------------


def _continues(cur: _Para, line: _Line) -> bool:
    """A new text block that is really the continuation of an unfinished sentence (e.g. across a page break)."""
    return (
        cur.kind is not _Kind.CONTAINER
        and not _is_terminal(cur.lines[-1].text)
        and line.text[:1].islower()
    )


def _build_paragraphs(lines: list[_Line], body_size: float, cfg: ParserConfig) -> list[_Para]:
    paras: list[_Para] = []
    cur: _Para | None = None
    for i, line in enumerate(lines):
        prev = lines[i - 1] if i > 0 else None
        cur_is_container = cur is not None and cur.kind is _Kind.CONTAINER
        boundary = (
            prev is None
            or line.block_start
            or _is_terminal(prev.text)
            or cur_is_container
        )
        cls = _classify(line, boundary=boundary, body_size=body_size, cfg=cfg)

        # "ARTICLE 2" followed by its title on the next line / block.
        if cur is not None and cur.kind is _Kind.CONTAINER and not cur.complete:
            if (cls is None or (cls.kind is _Kind.CONTAINER and not cls.numbered)) and (
                len(line.text) <= cfg.max_heading_chars and not _is_terminal(line.text)
            ):
                sep = " " if re.search(r"[.:\-–—]$", cur.label) else ". "
                cur.label = f"{cur.label}{sep}{line.text}"
                cur.lines.append(line)
                cur.complete = True
                continue

        # Wrapped, unnumbered heading spanning several lines of one block.
        if (
            cls is not None
            and cls.kind is _Kind.CONTAINER
            and not cls.numbered
            and cur is not None
            and cur.kind is _Kind.CONTAINER
            and not cur.numbered
            and line.block_id == cur.lines[-1].block_id
        ):
            cur.label = f"{cur.label} {line.text}"
            cur.lines.append(line)
            continue

        if cls is not None:
            cur = _Para(
                kind=cls.kind,
                lines=[line],
                label=cls.label,
                rank=cls.rank,
                numbered=cls.numbered,
                complete=cls.complete,
            )
            paras.append(cur)
            continue

        if cur is None or cur.kind is _Kind.CONTAINER:
            cur = _Para(kind=_Kind.BODY, lines=[line])
            paras.append(cur)
        elif line.block_start and not _continues(cur, line):
            cur = _Para(kind=_Kind.BODY, lines=[line])
            paras.append(cur)
        else:
            cur.lines.append(line)
    return paras


def _assemble_text(paras: list[_Para]) -> str:
    """Join paragraphs with a blank line; join wrapped lines with a space (de-hyphenating line-end hyphens)."""
    pieces: list[str] = []
    pos = 0
    for index, para in enumerate(paras):
        if index > 0:
            pieces.append("\n\n")
            pos += 2
        texts = [line.text for line in para.lines]
        joiners: list[str] = []
        for j in range(len(texts) - 1):
            a, b = texts[j], texts[j + 1]
            if len(a) >= 2 and a[-1] == "-" and a[-2].isalpha() and b[:1].islower():
                texts[j] = a[:-1]
                joiners.append("")
            else:
                joiners.append(" ")
        para.char_start = pos
        para.line_spans = []
        for j, line in enumerate(para.lines):
            start = pos
            pieces.append(texts[j])
            pos += len(texts[j])
            para.line_spans.append((line, start, pos))
            if j < len(joiners):
                pieces.append(joiners[j])
                pos += len(joiners[j])
        para.char_end = pos
    return "".join(pieces)


# --------------------------------------------------------------------------------------
# Step 4-5: section paths, units, chunk ranges
# --------------------------------------------------------------------------------------


def _assign_section_paths(paras: list[_Para]) -> None:
    """Containers (rank 0) reset the stack; a clause of depth *d* pops every entry of rank >= d."""
    stack: list[tuple[int, str]] = []
    for para in paras:
        if para.kind is _Kind.CONTAINER:
            stack.clear()
            stack.append((0, para.label[:160]))
        elif para.kind is _Kind.CLAUSE:
            while stack and stack[-1][0] >= para.rank:
                stack.pop()
            stack.append((para.rank, para.label))
        para.path = tuple(label for _, label in stack)


def _build_units(paras: list[_Para]) -> list[_Unit]:
    """Group paragraphs into clause units. Headings attach to the unit that follows them."""
    units: list[_Unit] = []
    pending: list[_Para] = []
    current: _Unit | None = None
    for para in paras:
        if para.kind is _Kind.CONTAINER:
            current = None
            pending.append(para)
        elif para.kind is _Kind.CLAUSE:
            current = _Unit(paras=[*pending, para], path=para.path)
            pending = []
            units.append(current)
        else:
            if current is None:
                current = _Unit(paras=[*pending, para], path=para.path)
                pending = []
                units.append(current)
            else:
                current.paras.append(para)
    if pending:
        units.append(_Unit(paras=pending, path=pending[-1].path))
    return units


def _split_range(text: str, start: int, end: int, max_chars: int, min_tail: int) -> list[tuple[int, int]]:
    """Split ``text[start:end]`` into pieces of at most ``max_chars`` at sentence / paragraph boundaries."""
    if end - start <= max_chars:
        return [(start, end)]
    cuts = [(m.start(), m.end()) for m in _SPLIT_RE.finditer(text, start, end)]
    pieces: list[tuple[int, int]] = []
    cursor = start
    while end - cursor > max_chars:
        limit = cursor + max_chars
        best: tuple[int, int] | None = None
        for cut_end, next_start in cuts:
            if cut_end <= cursor:
                continue
            if cut_end > limit:
                break
            best = (cut_end, next_start)
        if best is None:
            space = text.rfind(" ", cursor + 1, limit)
            best = (limit, limit) if space <= cursor else (space, space + 1)
        pieces.append((cursor, best[0]))
        cursor = best[1]
    pieces.append((cursor, end))
    if len(pieces) >= 2:
        tail_start, tail_end = pieces[-1]
        prev_start, _ = pieces[-2]
        if tail_end - tail_start < min_tail and tail_end - prev_start <= int(max_chars * 1.3):
            pieces[-2:] = [(prev_start, tail_end)]
    return pieces


def _boxes_for_range(
    starts: list[int], ends: list[int], lines: list[_Line], lo: int, hi: int
) -> tuple[list[BoundingBox], int, int]:
    index = bisect_right(ends, lo)
    merged: dict[int, list[float]] = {}
    while index < len(lines) and starts[index] < hi:
        x0, y0, x1, y1 = lines[index].bbox
        page = lines[index].page
        box = merged.get(page)
        if box is None:
            merged[page] = [x0, y0, x1, y1]
        else:
            box[0], box[1] = min(box[0], x0), min(box[1], y0)
            box[2], box[3] = max(box[2], x1), max(box[3], y1)
        index += 1
    if not merged:
        raise ParserError(f"no layout lines found for character range [{lo}, {hi})")
    pages = sorted(merged)
    boxes = [BoundingBox(page=p, x0=merged[p][0], y0=merged[p][1], x1=merged[p][2], y1=merged[p][3]) for p in pages]
    return boxes, pages[0], pages[-1]


def _make_chunks(
    units: list[_Unit],
    paras: list[_Para],
    full_text: str,
    cfg: ParserConfig,
    document_id: str,
    doc_sha256: str,
) -> list[ChunkRecord]:
    ordered: list[tuple[_Line, int, int]] = [span for para in paras for span in para.line_spans]
    lines = [line for line, _, _ in ordered]
    starts = [s for _, s, _ in ordered]
    ends = [e for _, _, e in ordered]

    ranges: list[tuple[int, int, tuple[str, ...]]] = []
    for unit in units:
        for lo, hi in _split_range(full_text, unit.start, unit.end, cfg.max_chunk_chars, cfg.min_tail_chars):
            if full_text[lo:hi].strip():
                ranges.append((lo, hi, unit.path))

    width = max(3, len(str(len(ranges))))
    chunks: list[ChunkRecord] = []
    for ordinal, (lo, hi, path) in enumerate(ranges, start=1):
        boxes, page_start, page_end = _boxes_for_range(starts, ends, lines, lo, hi)
        chunks.append(
            ChunkRecord(
                chunk_id=f"{document_id}_chk_{ordinal:0{width}d}",
                document_id=document_id,
                doc_sha256=doc_sha256,
                section_path=list(path),
                content=full_text[lo:hi],
                page_start=page_start,
                page_end=page_end,
                bounding_boxes=boxes,
                char_start=lo,
                char_end=hi,
            )
        )
    return chunks


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def default_document_id(doc_sha256: str) -> str:
    return f"doc_{doc_sha256[:12]}"


def parse_pdf_bytes(
    data: bytes,
    document_id: str | None = None,
    filename: str = "document.pdf",
    config: ParserConfig | None = None,
) -> ParsedDocument:
    """Parse a native digital PDF into layout-aware chunks."""
    cfg = config or ParserConfig()
    doc_sha256 = sha256_hex(data)
    document_id = document_id or default_document_id(doc_sha256)

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # pymupdf raises several unrelated types for corrupt input
        raise ParserError(f"unable to open PDF: {exc}") from exc

    with doc:
        if doc.needs_pass:
            raise EncryptedPdfError("PDF is password protected")
        page_count = doc.page_count
        if page_count < 1:
            raise ParserError("PDF has no pages")
        raw_lines, _ = _extract_lines(doc)

    if sum(len(line.text) for line in raw_lines) < cfg.min_chars_per_page * page_count:
        raise NoTextLayerError(
            "PDF has no usable text layer (scanned?). Only native digital PDFs are supported."
        )

    lines = _strip_page_furniture(raw_lines, page_count, cfg)
    if not lines:
        raise NoTextLayerError("PDF contained only headers/footers; no body text found")

    body_size = _body_font_size(lines)
    paras = _build_paragraphs(lines, body_size, cfg)
    full_text = _assemble_text(paras)
    _assign_section_paths(paras)
    units = _build_units(paras)
    chunks = _make_chunks(units, paras, full_text, cfg, document_id, doc_sha256)

    for chunk in chunks:  # invariant the citation layer in Milestone 2 relies on
        if full_text[chunk.char_start : chunk.char_end] != chunk.content:
            raise ParserError(f"offset invariant violated for {chunk.chunk_id}")

    return ParsedDocument(
        document_id=document_id,
        doc_sha256=doc_sha256,
        filename=filename,
        page_count=page_count,
        full_text=full_text,
        chunks=chunks,
    )


def parse_pdf_file(
    path: Path | str, document_id: str | None = None, config: ParserConfig | None = None
) -> ParsedDocument:
    p = Path(path)
    return parse_pdf_bytes(p.read_bytes(), document_id=document_id, filename=p.name, config=config)
