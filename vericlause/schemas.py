"""Public API request/response contracts (Milestone 2)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from .models import BoundingBox

SnakeCase = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{1,63}$")]
DocumentIdStr = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.\-]+$")]


class Claim(BaseModel):
    statement: str = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)
    supporting_quote: str = Field(min_length=1)


class ResolvedCitation(BaseModel):
    document_id: str
    document_name: str
    section_path: list[str]
    page: int = Field(ge=1)
    bounding_boxes: list[BoundingBox]
    rerank_score: float
    rerank_logit: float

    @field_validator("rerank_score")
    @classmethod
    def _round_score(cls, v: float) -> float:
        return round(v, 4)

    @field_validator("rerank_logit")
    @classmethod
    def _round_logit(cls, v: float) -> float:
        return round(v, 3)


class Telemetry(BaseModel):
    retrieval_ms: int = Field(ge=0)
    rerank_ms: int = Field(ge=0)
    generation_ms: int = Field(ge=0)


QueryStatus = Literal["supported", "partially_supported", "abstained"]


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    document_ids: list[DocumentIdStr] | None = Field(default=None, max_length=50)


class QueryResponse(BaseModel):
    """Contract #1 — POST /query."""

    status: QueryStatus
    abstention_reason: str | None
    claims: list[Claim]
    resolved_citations: dict[str, ResolvedCitation]
    telemetry: Telemetry


# ---------------------------------------------------------------- Contract #2: /compare

ApplicablePartyT = Literal["both", "vendor_only", "customer_only", "unspecified"]
RelationshipT = Literal["equivalent", "minor_variation", "conditional_conflict", "direct_conflict", "not_comparable"]


class ContractClause(BaseModel):
    document_id: str
    evidence_id: str
    applicable_party: ApplicablePartyT
    notice_period_days: int | None = Field(ge=0, le=3650)
    condition: SnakeCase
    exceptions: list[SnakeCase]


class CompareRequest(BaseModel):
    document_id_a: DocumentIdStr
    document_id_b: DocumentIdStr
    clause_type: str = "termination_notice"

    @model_validator(mode="after")
    def _distinct(self) -> "CompareRequest":
        if self.document_id_a == self.document_id_b:
            raise ValueError("document_id_a and document_id_b must differ")
        return self


class CompareResponse(BaseModel):
    """Contract #2 — POST /compare."""

    clause_type: str
    contract_a: ContractClause
    contract_b: ContractClause
    resolved_citations: dict[str, ResolvedCitation]
    relationship: RelationshipT
    summary: str = Field(min_length=1)


class CompareAbstention(BaseModel):
    """Body of the HTTP 422 returned (under ``detail``) when /compare cannot produce verified output."""

    status: Literal["abstained"] = "abstained"
    abstention_reason: str
    clause_type: str


# ---------------------------------------------------------------- documents

class UploadAccepted(BaseModel):
    document_id: str
    doc_sha256: str
    filename: str
    status: Literal["processing"] = "processing"


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    page_count: int
    chunk_count: int
    doc_sha256: str
    ingested_at: datetime | None = None


class DocumentStatus(BaseModel):
    document_id: str
    status: Literal["processing", "completed", "failed"]
    filename: str | None = None
    page_count: int | None = None
    chunk_count: int | None = None
    doc_sha256: str | None = None
    error: str | None = None
