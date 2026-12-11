"""Read-only document catalog (names, listing) used by the API and the QA service."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from .db import ChunkRow, DocumentRow
from .schemas import DocumentInfo


class DocumentCatalog(Protocol):
    async def get_names(self, document_ids: Sequence[str]) -> dict[str, str]:
        """Map of *existing* document ids to filenames; unknown ids are absent."""
        ...

    async def list_documents(self) -> list[DocumentInfo]: ...

    async def get_document(self, document_id: str) -> DocumentInfo | None: ...


class DbDocumentCatalog:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = session_factory

    async def get_names(self, document_ids: Sequence[str]) -> dict[str, str]:
        if not document_ids:
            return {}
        async with self._sessions() as session:
            rows = await session.execute(
                select(DocumentRow.document_id, DocumentRow.filename).where(
                    DocumentRow.document_id.in_(list(document_ids))
                )
            )
            return {doc_id: name for doc_id, name in rows.all()}

    def _info_query(self):  # type: ignore[no-untyped-def]
        return (
            select(
                DocumentRow.document_id,
                DocumentRow.filename,
                DocumentRow.page_count,
                DocumentRow.doc_sha256,
                DocumentRow.ingested_at,
                func.count(ChunkRow.chunk_id),
            )
            .join(ChunkRow, ChunkRow.document_id == DocumentRow.document_id, isouter=True)
            .group_by(DocumentRow.document_id)
        )

    async def list_documents(self) -> list[DocumentInfo]:
        async with self._sessions() as session:
            rows = (await session.execute(self._info_query().order_by(DocumentRow.document_id))).all()
        return [
            DocumentInfo(document_id=d, filename=f, page_count=p, doc_sha256=s, ingested_at=t, chunk_count=int(n))
            for d, f, p, s, t, n in rows
        ]

    async def get_document(self, document_id: str) -> DocumentInfo | None:
        async with self._sessions() as session:
            row = (
                await session.execute(self._info_query().where(DocumentRow.document_id == document_id))
            ).first()
        if row is None:
            return None
        d, f, p, s, t, n = row
        return DocumentInfo(document_id=d, filename=f, page_count=p, doc_sha256=s, ingested_at=t, chunk_count=int(n))
