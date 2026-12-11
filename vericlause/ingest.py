"""PDF -> parsed chunks -> embeddings -> PostgreSQL."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from .config import Settings
from .db import ChunkRow, DocumentRow
from .embeddings import Embedder
from .models import IngestResult
from .parser import ParserConfig, default_document_id, parse_pdf_bytes, sha256_hex

logger = logging.getLogger(__name__)


class IngestConflictError(Exception):
    """Raised when the document id or content hash collides with an existing document."""


async def ingest_pdf(
    path: Path,
    *,
    session_factory: async_sessionmaker[AsyncSession],
    embedder: Embedder,
    settings: Settings,
    document_id: str | None = None,
    force: bool = False,
) -> IngestResult:
    data = await asyncio.to_thread(path.read_bytes)
    sha = sha256_hex(data)
    doc_id = document_id or default_document_id(sha)

    async with session_factory() as session:
        by_sha = await session.scalar(select(DocumentRow).where(DocumentRow.doc_sha256 == sha))
        by_id = await session.get(DocumentRow, doc_id)

    if not force:
        if by_sha is not None and by_sha.document_id == doc_id:
            chunk_count = await _count_chunks(session_factory, doc_id)
            return IngestResult(
                document_id=doc_id, doc_sha256=sha, page_count=by_sha.page_count,
                chunk_count=chunk_count, status="skipped_unchanged",
            )
        if by_sha is not None:
            raise IngestConflictError(
                f"identical content is already ingested as {by_sha.document_id!r}; use --force to replace it"
            )
        if by_id is not None:
            raise IngestConflictError(
                f"document_id {doc_id!r} already exists with different content; use --force to replace it"
            )

    parsed = await asyncio.to_thread(
        parse_pdf_bytes, data, doc_id, path.name, ParserConfig(max_chunk_chars=settings.chunk_max_chars)
    )
    embeddings = await asyncio.to_thread(embedder.embed_passages, [c.retrieval_text for c in parsed.chunks])
    if len(embeddings) != len(parsed.chunks):
        raise RuntimeError("embedding count does not match chunk count")

    replaced = by_sha is not None or by_id is not None
    async with session_factory() as session, session.begin():
        if replaced:
            await session.execute(delete(DocumentRow).where(DocumentRow.document_id == doc_id))
            await session.execute(delete(DocumentRow).where(DocumentRow.doc_sha256 == sha))
        session.add(
            DocumentRow(
                document_id=doc_id,
                doc_sha256=sha,
                filename=parsed.filename,
                page_count=parsed.page_count,
                full_text=parsed.full_text,
            )
        )
        await session.flush()
        session.add_all(
            ChunkRow(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                doc_sha256=chunk.doc_sha256,
                ordinal=ordinal,
                section_path=chunk.section_path,
                content=chunk.content,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                bounding_boxes=[b.model_dump(mode="json") for b in chunk.bounding_boxes],
                char_start=chunk.char_start,
                char_end=chunk.char_end,
                embedding=vector,
            )
            for ordinal, (chunk, vector) in enumerate(zip(parsed.chunks, embeddings), start=1)
        )
    logger.info("ingested %s: %d pages, %d chunks", doc_id, parsed.page_count, len(parsed.chunks))
    return IngestResult(
        document_id=doc_id,
        doc_sha256=sha,
        page_count=parsed.page_count,
        chunk_count=len(parsed.chunks),
        status="replaced" if replaced else "ingested",
    )


async def _count_chunks(session_factory: async_sessionmaker[AsyncSession], document_id: str) -> int:
    from sqlalchemy import func

    async with session_factory() as session:
        return int(
            await session.scalar(select(func.count(ChunkRow.chunk_id)).where(ChunkRow.document_id == document_id)) or 0
        )
