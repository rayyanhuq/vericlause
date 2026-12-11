"""Hybrid retrieval: dense (pgvector) + sparse (BM25) -> RRF -> cross-encoder rerank."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from datetime import datetime
from time import perf_counter

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import defer

from .config import Settings
from .db import ChunkRow, chunk_row_to_record
from .embeddings import Embedder
from .fusion import reciprocal_rank_fusion
from .models import ChunkRecord, RankedChunk, RetrievalResult, build_retrieval_text
from .reranker import Reranker
from .sparse import SparseIndex

logger = logging.getLogger(__name__)

_Scope = tuple[str, ...] | None
_Fingerprint = tuple[int, datetime | None]


class HybridRetriever:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        embedder: Embedder,
        reranker: Reranker,
        settings: Settings,
    ) -> None:
        self._sessions = session_factory
        self._embedder = embedder
        self._reranker = reranker
        self._settings = settings
        self._sparse_cache: dict[_Scope, tuple[_Fingerprint, SparseIndex]] = {}
        self._sparse_lock = asyncio.Lock()

    # ------------------------------------------------------------------ public API

    async def search(self, query: str, *, document_ids: Sequence[str] | None = None) -> RetrievalResult:
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")
        started = perf_counter()
        scope: _Scope = tuple(sorted(set(document_ids))) if document_ids else None
        cfg = self._settings

        query_vector = await asyncio.to_thread(self._embedder.embed_query, query)
        dense, sparse = await asyncio.gather(
            self._dense_search(query_vector, scope),
            self._sparse_search(query, scope),
        )
        dense_ids = [cid for cid, _ in dense]
        sparse_ids = [cid for cid, _ in sparse]
        dense_info = {cid: (rank, score) for rank, (cid, score) in enumerate(dense, start=1)}
        sparse_info = {cid: (rank, score) for rank, (cid, score) in enumerate(sparse, start=1)}

        fused = reciprocal_rank_fusion([dense_ids, sparse_ids], k=cfg.rrf_k)
        candidates = fused[: cfg.rerank_candidates]
        fused_ids = [cid for cid, _ in fused]
        if not candidates:
            total = (perf_counter() - started) * 1000.0
            return RetrievalResult(
                query=query, hits=[], dense_ids=dense_ids, sparse_ids=sparse_ids, fused_ids=fused_ids,
                elapsed_ms=total, retrieval_ms=total, rerank_ms=0.0,
            )

        records = await self.fetch_chunks([cid for cid, _ in candidates])
        ordered = [(cid, rrf, records[cid]) for cid, rrf in candidates if cid in records]
        rerank_started = perf_counter()
        retrieval_ms = (rerank_started - started) * 1000.0
        scores = await asyncio.to_thread(
            self._reranker.score, query, [rec.retrieval_text for _, _, rec in ordered]
        )
        rerank_ms = (perf_counter() - rerank_started) * 1000.0

        ranked = sorted(zip(ordered, scores), key=lambda pair: (-pair[1].logit, pair[0][0]))
        hits: list[RankedChunk] = []
        for final_rank, ((cid, rrf, record), score) in enumerate(ranked[: cfg.final_top_k], start=1):
            d_rank, d_score = dense_info.get(cid, (None, None))
            s_rank, s_score = sparse_info.get(cid, (None, None))
            hits.append(
                RankedChunk(
                    final_rank=final_rank,
                    chunk=record,
                    rerank_logit=score.logit,
                    rerank_score=score.score,
                    rrf_score=rrf,
                    dense_rank=d_rank,
                    dense_score=d_score,
                    sparse_rank=s_rank,
                    sparse_score=s_score,
                )
            )
        return RetrievalResult(
            query=query,
            hits=hits,
            dense_ids=dense_ids,
            sparse_ids=sparse_ids,
            fused_ids=fused_ids,
            elapsed_ms=(perf_counter() - started) * 1000.0,
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
        )

    async def fetch_chunks(self, chunk_ids: Sequence[str]) -> dict[str, ChunkRecord]:
        if not chunk_ids:
            return {}
        async with self._sessions() as session:
            rows = (
                await session.execute(
                    select(ChunkRow).options(defer(ChunkRow.embedding)).where(ChunkRow.chunk_id.in_(list(chunk_ids)))
                )
            ).scalars()
            return {row.chunk_id: chunk_row_to_record(row) for row in rows}

    # ------------------------------------------------------------------ dense

    async def _dense_search(self, query_vector: list[float], scope: _Scope) -> list[tuple[str, float]]:
        cfg = self._settings
        distance = ChunkRow.embedding.cosine_distance(query_vector).label("distance")
        stmt = select(ChunkRow.chunk_id, distance).order_by(distance).limit(cfg.dense_top_k)
        if scope:
            stmt = stmt.where(ChunkRow.document_id.in_(scope))
        async with self._sessions() as session, session.begin():
            await session.execute(text(f"SET LOCAL hnsw.ef_search = {int(cfg.hnsw_ef_search)}"))
            if cfg.hnsw_iterative_scan:
                await session.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))
            rows = (await session.execute(stmt)).all()
        return [(str(cid), 1.0 - float(dist)) for cid, dist in rows]

    # ------------------------------------------------------------------ sparse

    async def _sparse_search(self, query: str, scope: _Scope) -> list[tuple[str, float]]:
        index = await self._get_sparse_index(scope)
        hits = await asyncio.to_thread(index.search, query, self._settings.sparse_top_k)
        return [(h.chunk_id, h.score) for h in hits]

    async def _get_sparse_index(self, scope: _Scope) -> SparseIndex:
        async with self._sparse_lock:
            async with self._sessions() as session:
                fp_stmt = select(func.count(ChunkRow.chunk_id), func.max(ChunkRow.ingested_at))
                if scope:
                    fp_stmt = fp_stmt.where(ChunkRow.document_id.in_(scope))
                count, latest = (await session.execute(fp_stmt)).one()
                fingerprint: _Fingerprint = (int(count), latest)
                cached = self._sparse_cache.get(scope)
                if cached is not None and cached[0] == fingerprint:
                    return cached[1]

                stmt = select(ChunkRow.chunk_id, ChunkRow.section_path, ChunkRow.content).order_by(
                    ChunkRow.document_id, ChunkRow.ordinal
                )
                if scope:
                    stmt = stmt.where(ChunkRow.document_id.in_(scope))
                rows = (await session.execute(stmt)).all()

            ids = [r.chunk_id for r in rows]
            texts = [build_retrieval_text(list(r.section_path), r.content) for r in rows]
            index = await asyncio.to_thread(SparseIndex, ids, texts)
            self._sparse_cache[scope] = (fingerprint, index)
            logger.info("built BM25 index over %d chunks (scope=%s)", len(ids), scope or "all")
            return index
