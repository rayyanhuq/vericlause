"""Evidence-verified question answering and structured clause comparison."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable, Mapping, Sequence
from time import perf_counter
from typing import Literal, Protocol, TypeVar

from pydantic import BaseModel

from .citations import EvidenceItem, verify_claim
from .clauses import (
    CLAUSE_TYPES,
    LLMComparison,
    classify_relationship,
    summary_is_grounded,
    template_summary,
    verify_extraction,
)
from .config import Settings
from .catalog import DocumentCatalog
from .llm import GenerationRequest, LLMAnswer, LLMClient, LLMOutputError, parse_llm_json
from .models import RankedChunk, RetrievalResult
from .schemas import (
    Claim,
    CompareResponse,
    QueryResponse,
    ResolvedCitation,
    Telemetry,
)

logger = logging.getLogger(__name__)
M = TypeVar("M", bound=BaseModel)


class RetrieverLike(Protocol):
    async def search(self, query: str, *, document_ids: Sequence[str] | None = None) -> RetrievalResult: ...


class ComparisonAbstained(Exception):
    """/compare could not produce fully verified output; the API maps this to HTTP 422."""

    def __init__(self, reason: str, clause_type: str) -> None:
        super().__init__(reason)
        self.reason = reason
        self.clause_type = clause_type


def _ms(value: float) -> int:
    return max(0, int(round(value)))


def make_evidence(
    evidence_id: str, hit: RankedChunk, document_name: str, contract: Literal["A", "B"] | None = None
) -> EvidenceItem:
    chunk = hit.chunk
    return EvidenceItem(
        evidence_id=evidence_id,
        document_id=chunk.document_id,
        document_name=document_name,
        section_path=list(chunk.section_path),
        content=chunk.content,
        contract=contract,
        rerank_score=hit.rerank_score,
        rerank_logit=hit.rerank_logit,
        page_start=chunk.page_start,
        bounding_boxes=list(chunk.bounding_boxes),
    )


def resolve_citations(evidence: Mapping[str, EvidenceItem], ids: Iterable[str]) -> dict[str, ResolvedCitation]:
    resolved: dict[str, ResolvedCitation] = {}
    for evidence_id in sorted(set(ids)):
        item = evidence[evidence_id]
        resolved[evidence_id] = ResolvedCitation(
            document_id=item.document_id,
            document_name=item.document_name,
            section_path=item.section_path,
            page=item.page_start,
            bounding_boxes=item.bounding_boxes,
            rerank_score=item.rerank_score,
            rerank_logit=item.rerank_logit,
        )
    return resolved


class QAService:
    def __init__(
        self, retriever: RetrieverLike, catalog: DocumentCatalog, llm: LLMClient, settings: Settings
    ) -> None:
        self._retriever = retriever
        self._catalog = catalog
        self._llm = llm
        self._settings = settings

    async def _generate(self, request: GenerationRequest, model: type[M]) -> M:
        """One call plus one retry when the model returns malformed JSON."""
        last: LLMOutputError | None = None
        for attempt in (1, 2):
            raw = await self._llm.generate(request)
            try:
                return parse_llm_json(raw, model)
            except LLMOutputError as exc:
                last = exc
                logger.warning("LLM output invalid (attempt %d): %s", attempt, exc)
        assert last is not None
        raise last

    # ------------------------------------------------------------------ /query

    async def answer(self, question: str, document_ids: Sequence[str] | None = None) -> QueryResponse:
        cfg = self._settings
        result = await self._retriever.search(question, document_ids=document_ids)
        telemetry = Telemetry(
            retrieval_ms=_ms(result.retrieval_ms), rerank_ms=_ms(result.rerank_ms), generation_ms=0
        )

        def abstain(reason: str, generation_ms: int = 0) -> QueryResponse:
            return QueryResponse(
                status="abstained",
                abstention_reason=reason,
                claims=[],
                resolved_citations={},
                telemetry=telemetry.model_copy(update={"generation_ms": generation_ms}),
            )

        if not result.hits:
            return abstain("no_relevant_evidence: retrieval returned no candidate passages")
        threshold = cfg.abstain_logit_threshold
        best = result.hits[0].rerank_logit
        if best < threshold:
            return abstain(
                f"insufficient_evidence: best rerank_logit {best:.3f} is below the threshold {threshold:.3f}"
            )

        selected = [h for h in result.hits if h.rerank_logit >= threshold][: cfg.qa_max_evidence]
        names = await self._catalog.get_names(sorted({h.chunk.document_id for h in selected}))
        evidence: dict[str, EvidenceItem] = {}
        for position, hit in enumerate(selected, start=1):
            evidence_id = f"EVIDENCE_{position:02d}"
            evidence[evidence_id] = make_evidence(
                evidence_id, hit, names.get(hit.chunk.document_id, hit.chunk.document_id)
            )

        started = perf_counter()
        llm_answer = await self._generate(
            GenerationRequest(task="answer", question=question, evidence=list(evidence.values())), LLMAnswer
        )
        generation_ms = _ms((perf_counter() - started) * 1000.0)

        if llm_answer.abstain or not llm_answer.claims:
            reason = (llm_answer.abstain_reason or "the evidence does not answer the question").strip()[:300]
            return abstain(f"model_abstained: {reason}", generation_ms)

        verified: list[Claim] = []
        rejections: list[str] = []
        for claim in llm_answer.claims:
            ok, reason = verify_claim(
                claim, evidence, min_quote_words=cfg.min_quote_words, verify_numbers=cfg.verify_numbers
            )
            if ok is not None:
                verified.append(ok)
            else:
                rejections.append(str(reason))
        if rejections:
            logger.info("rejected %d/%d claims: %s", len(rejections), len(llm_answer.claims), rejections)
        if not verified:
            return abstain(
                f"no_verifiable_claims: {len(rejections)} generated claim(s) failed citation verification "
                f"({', '.join(sorted(set(rejections)))})",
                generation_ms,
            )

        cited = [eid for claim in verified for eid in claim.evidence_ids]
        return QueryResponse(
            status="partially_supported" if rejections else "supported",
            abstention_reason=None,
            claims=verified,
            resolved_citations=resolve_citations(evidence, cited),
            telemetry=telemetry.model_copy(update={"generation_ms": generation_ms}),
        )

    # ------------------------------------------------------------------ /compare

    async def compare(self, document_id_a: str, document_id_b: str, clause_type: str) -> CompareResponse:
        spec = CLAUSE_TYPES.get(clause_type)
        if spec is None:
            raise ValueError(f"unsupported clause_type {clause_type!r}")
        cfg = self._settings
        threshold = cfg.abstain_logit_threshold

        result_a, result_b = await asyncio.gather(
            self._retriever.search(spec.retrieval_query, document_ids=[document_id_a]),
            self._retriever.search(spec.retrieval_query, document_ids=[document_id_b]),
        )
        names = await self._catalog.get_names([document_id_a, document_id_b])

        evidence: dict[str, EvidenceItem] = {}
        for label, doc_id, result in (("A", document_id_a, result_a), ("B", document_id_b, result_b)):
            usable = [h for h in result.hits if h.rerank_logit >= threshold][: cfg.compare_evidence_per_doc]
            if not usable:
                best = f"{result.hits[0].rerank_logit:.3f}" if result.hits else "n/a"
                raise ComparisonAbstained(
                    f"insufficient_evidence: no {clause_type} clause found in contract {label} ({doc_id}); "
                    f"best rerank_logit {best} vs threshold {threshold:.3f}",
                    clause_type,
                )
            for position, hit in enumerate(usable, start=1):
                evidence_id = f"EVIDENCE_{label}{position}"
                evidence[evidence_id] = make_evidence(
                    evidence_id, hit, names.get(doc_id, doc_id), contract=label  # type: ignore[arg-type]
                )

        started = perf_counter()
        llm_out = await self._generate(
            GenerationRequest(
                task="compare",
                question=spec.description,
                clause_type=clause_type,
                evidence=list(evidence.values()),
            ),
            LLMComparison,
        )
        generation_ms = _ms((perf_counter() - started) * 1000.0)

        if llm_out.contract_a is None or llm_out.contract_b is None:
            reason = (llm_out.abstain_reason or "the model found no matching clause").strip()[:300]
            raise ComparisonAbstained(f"model_abstained: {reason}", clause_type)

        clause_a, why_a = verify_extraction(
            llm_out.contract_a, evidence, contract="A", min_quote_words=cfg.min_quote_words
        )
        clause_b, why_b = verify_extraction(
            llm_out.contract_b, evidence, contract="B", min_quote_words=cfg.min_quote_words
        )
        if clause_a is None or clause_b is None:
            problems = []
            if clause_a is None:
                problems.append(f"contract_a: {why_a}")
            if clause_b is None:
                problems.append(f"contract_b: {why_b}")
            raise ComparisonAbstained(f"unverifiable_extraction: {'; '.join(problems)}", clause_type)

        summary = (llm_out.summary or "").strip()
        if not summary_is_grounded(summary, clause_a, clause_b):
            summary = template_summary(clause_a, clause_b)

        logger.info(
            "compare %s: retrieval_ms=%d/%d rerank_ms=%d/%d generation_ms=%d",
            clause_type, _ms(result_a.retrieval_ms), _ms(result_b.retrieval_ms),
            _ms(result_a.rerank_ms), _ms(result_b.rerank_ms), generation_ms,
        )
        return CompareResponse(
            clause_type=clause_type,
            contract_a=clause_a,
            contract_b=clause_b,
            resolved_citations=resolve_citations(evidence, [clause_a.evidence_id, clause_b.evidence_id]),
            relationship=classify_relationship(clause_a, clause_b),
            summary=summary,
        )
