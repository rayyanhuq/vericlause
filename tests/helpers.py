"""Stubs shared by Milestone 2 tests: no database, no models, no network."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from vericlause.config import Settings
from vericlause.llm import GenerationRequest, LLMError
from vericlause.models import BoundingBox, ChunkRecord, RankedChunk, RetrievalResult
from vericlause.schemas import DocumentInfo

SHA = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"

CONTENT_A = (
    "2.2 Termination for Convenience. Either party may terminate this Agreement upon thirty (30) days "
    "prior written notice to the other party for any reason or no reason."
)
CONTENT_B = (
    "8.1 Termination for Convenience. Only the Supplier may terminate this Agreement for convenience upon "
    "sixty (60) days prior written notice to the Customer, except in the event of material breach by the Customer."
)
CONTENT_LATE = "3.2 Late Payment. Any undisputed amount not paid when due shall bear interest at 1.5% per month."


def make_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {"llm_mock": True, "abstain_logit_threshold": -1.0}
    base.update(overrides)
    return Settings(_env_file=None, **base)  # type: ignore[call-arg]


def make_chunk(
    doc: str = "doc_001",
    n: int = 1,
    content: str = CONTENT_A,
    path: list[str] | None = None,
    page: int = 1,
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=f"{doc}_chk_{n:03d}",
        document_id=doc,
        doc_sha256=SHA,
        section_path=path or ["ARTICLE 2. TERM AND TERMINATION", "2.2 Termination for Convenience"],
        content=content,
        page_start=page,
        page_end=page,
        bounding_boxes=[BoundingBox(page=page, x0=72.0, y0=214.5, x1=540.2, y1=298.0)],
        char_start=0,
        char_end=len(content),
    )


def make_hit(rank: int, chunk: ChunkRecord, logit: float) -> RankedChunk:
    import math

    return RankedChunk(
        final_rank=rank,
        chunk=chunk,
        rerank_logit=logit,
        rerank_score=1.0 / (1.0 + math.exp(-logit)),
        rrf_score=0.03,
        dense_rank=rank,
        dense_score=0.8,
        sparse_rank=rank,
        sparse_score=5.0,
    )


class StubRetriever:
    """Returns pre-baked hits; ``by_doc`` is consulted when the search is scoped to exactly one document."""

    def __init__(self, hits: list[RankedChunk], by_doc: dict[str, list[RankedChunk]] | None = None) -> None:
        self.hits = hits
        self.by_doc = by_doc or {}
        self.calls: list[tuple[str, Sequence[str] | None]] = []

    async def search(self, query: str, *, document_ids: Sequence[str] | None = None) -> RetrievalResult:
        self.calls.append((query, document_ids))
        hits = self.hits
        if document_ids and len(document_ids) == 1 and document_ids[0] in self.by_doc:
            hits = self.by_doc[document_ids[0]]
        ordered = sorted(hits, key=lambda h: -h.rerank_logit)
        ranked = [h.model_copy(update={"final_rank": i}) for i, h in enumerate(ordered, start=1)]
        ids = [h.chunk.chunk_id for h in ranked]
        return RetrievalResult(
            query=query, hits=ranked, dense_ids=ids, sparse_ids=ids, fused_ids=ids,
            elapsed_ms=150.0, retrieval_ms=38.4, rerank_ms=111.6,
        )


class FakeCatalog:
    def __init__(self, names: dict[str, str] | None = None) -> None:
        self.names = names if names is not None else {"doc_001": "sample_msa.pdf", "doc_002": "vendor_msa.pdf"}

    async def get_names(self, document_ids: Sequence[str]) -> dict[str, str]:
        return {d: self.names[d] for d in document_ids if d in self.names}

    async def list_documents(self) -> list[DocumentInfo]:
        return [
            DocumentInfo(document_id=d, filename=n, page_count=3, chunk_count=18, doc_sha256=SHA)
            for d, n in self.names.items()
        ]

    async def get_document(self, document_id: str) -> DocumentInfo | None:
        if document_id not in self.names:
            return None
        return DocumentInfo(
            document_id=document_id, filename=self.names[document_id], page_count=3, chunk_count=18, doc_sha256=SHA
        )


class ScriptedLLM:
    """Returns queued raw strings (dicts are JSON-encoded); repeats the last one when exhausted."""

    def __init__(self, *outputs: str | dict[str, Any]) -> None:
        self.outputs = [o if isinstance(o, str) else json.dumps(o) for o in outputs]
        self.requests: list[GenerationRequest] = []

    async def generate(self, request: GenerationRequest) -> str:
        self.requests.append(request)
        index = min(len(self.requests) - 1, len(self.outputs) - 1)
        return self.outputs[index]


class ExplodingLLM:
    async def generate(self, request: GenerationRequest) -> str:  # pragma: no cover - must never run
        raise AssertionError("the LLM must not be called in this scenario")


class FailingLLM:
    async def generate(self, request: GenerationRequest) -> str:
        raise LLMError("upstream timeout")


QUOTE_A = "Either party may terminate this Agreement upon thirty (30) days prior written notice"
