"""Pydantic v2 data contracts shared across ingestion, storage and retrieval."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Sha256Hex = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


def build_retrieval_text(section_path: list[str], content: str) -> str:
    """Text used for BOTH dense embedding and BM25 so the two retrievers see the same view.

    The breadcrumb (e.g. ``ARTICLE 2. TERM AND TERMINATION > 2.2 Termination for Convenience``)
    is prepended so clause captions and article titles are searchable even for continuation
    chunks whose own text no longer repeats them.
    """
    if not section_path:
        return content
    return " > ".join(section_path) + "\n" + content


class BoundingBox(BaseModel):
    """Axis-aligned box in PDF points (origin top-left, as reported by PyMuPDF)."""

    model_config = ConfigDict(frozen=True)

    page: int = Field(ge=1, description="1-based page number")
    x0: float
    y0: float
    x1: float
    y1: float

    @field_validator("x0", "y0", "x1", "y1")
    @classmethod
    def _round(cls, value: float) -> float:
        return round(float(value), 2)

    @model_validator(mode="after")
    def _ordered(self) -> "BoundingBox":
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError("bounding box corners are inverted")
        return self


class ChunkRecord(BaseModel):
    """Layout-aware chunk — the exact data contract persisted in PostgreSQL."""

    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    doc_sha256: Sha256Hex
    section_path: list[str]
    content: str = Field(min_length=1)
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    bounding_boxes: list[BoundingBox] = Field(min_length=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=1)

    @model_validator(mode="after")
    def _consistent(self) -> "ChunkRecord":
        if self.page_end < self.page_start:
            raise ValueError("page_end < page_start")
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be > char_start")
        if len(self.content) != self.char_end - self.char_start:
            raise ValueError("content length does not match [char_start, char_end)")
        return self

    @property
    def retrieval_text(self) -> str:
        return build_retrieval_text(self.section_path, self.content)


class ParsedDocument(BaseModel):
    """Output of the PDF parser: normalized full text plus its chunks."""

    document_id: str
    doc_sha256: Sha256Hex
    filename: str
    page_count: int = Field(ge=1)
    #: Normalized reading-order text. ``full_text[c.char_start:c.char_end] == c.content`` for every chunk.
    full_text: str
    chunks: list[ChunkRecord]


class IngestResult(BaseModel):
    document_id: str
    doc_sha256: Sha256Hex
    page_count: int
    chunk_count: int
    status: str = Field(description="ingested | replaced | skipped_unchanged")


class RankedChunk(BaseModel):
    """A final retrieval hit with every stage's evidence attached."""

    final_rank: int = Field(ge=1)
    chunk: ChunkRecord
    #: Raw cross-encoder logit — the quantity Milestone 2 will threshold for abstention.
    rerank_logit: float
    #: sigmoid(rerank_logit) in (0, 1).
    rerank_score: float
    rrf_score: float
    dense_rank: int | None = None
    dense_score: float | None = Field(default=None, description="cosine similarity")
    sparse_rank: int | None = None
    sparse_score: float | None = Field(default=None, description="BM25Okapi score")


class RetrievalResult(BaseModel):
    query: str
    hits: list[RankedChunk]
    dense_ids: list[str]
    sparse_ids: list[str]
    fused_ids: list[str]
    elapsed_ms: float
    #: Embedding + dense + sparse + fusion + chunk fetch.
    retrieval_ms: float = 0.0
    #: Cross-encoder scoring only.
    rerank_ms: float = 0.0
