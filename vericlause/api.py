"""FastAPI application: document upload (BackgroundTasks), /query, /compare."""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from .catalog import DbDocumentCatalog, DocumentCatalog
from .clauses import CLAUSE_TYPES
from .config import Settings, get_settings
from .jobs import JobRegistry
from .llm import LLMClient, LLMError, build_llm
from .models import IngestResult
from .parser import default_document_id, sha256_hex
from .qa import ComparisonAbstained, QAService, RetrieverLike
from .schemas import (
    CompareAbstention,
    CompareRequest,
    CompareResponse,
    DocumentInfo,
    DocumentStatus,
    QueryRequest,
    QueryResponse,
    UploadAccepted,
)

logger = logging.getLogger(__name__)

IngestRunner = Callable[[Path, str, bool], Awaitable[IngestResult]]
_DOC_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,100}$")


@dataclass
class Services:
    settings: Settings
    qa: QAService
    catalog: DocumentCatalog
    jobs: JobRegistry
    ingest_runner: IngestRunner


def _safe_filename(name: str | None) -> str:
    base = Path(name or "upload.pdf").name
    cleaned = re.sub(r"[^\w.\- ]", "_", base).strip(" .") or "upload.pdf"
    return cleaned[:150]


async def _run_ingest(services: Services, tmp_dir: Path, path: Path, document_id: str, force: bool) -> None:
    try:
        result = await services.ingest_runner(path, document_id, force)
        services.jobs.complete(document_id, chunk_count=result.chunk_count, page_count=result.page_count)
    except Exception as exc:  # surfaced to the client via GET /documents/{id}
        logger.exception("ingestion of %s failed", document_id)
        services.jobs.fail(document_id, f"{type(exc).__name__}: {exc}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def create_app(
    settings: Settings | None = None,
    *,
    retriever: RetrieverLike | None = None,
    catalog: DocumentCatalog | None = None,
    llm: LLMClient | None = None,
    ingest_runner: IngestRunner | None = None,
) -> FastAPI:
    """Application factory. Any dependency left ``None`` is built from settings at startup
    (real PostgreSQL + BGE models); passing stubs lets tests run with none of that."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine: Any = None
        ret, cat, runner = retriever, catalog, ingest_runner
        if ret is None or cat is None or runner is None:
            from .db import init_db, make_engine, make_session_factory
            from .embeddings import Embedder
            from .ingest import ingest_pdf
            from .reranker import Reranker
            from .retrieval import HybridRetriever

            engine = make_engine(cfg)
            await init_db(engine)
            sessions = make_session_factory(engine)
            embedder, reranker = Embedder(cfg), Reranker(cfg)
            real_retriever = HybridRetriever(sessions, embedder, reranker, cfg)
            ret = ret or real_retriever
            cat = cat or DbDocumentCatalog(sessions)

            async def real_runner(path: Path, document_id: str, force: bool) -> IngestResult:
                return await ingest_pdf(
                    path, session_factory=sessions, embedder=embedder, settings=cfg,
                    document_id=document_id, force=force,
                )

            runner = runner or real_runner
            if cfg.api_warmup:
                logger.info("warming up embedding and reranker models")
                await asyncio.to_thread(embedder.embed_query, "warmup")
                await asyncio.to_thread(reranker.score, "warmup", ["warmup"])
        generator = llm or build_llm(cfg)
        app.state.services = Services(
            settings=cfg,
            qa=QAService(ret, cat, generator, cfg),
            catalog=cat,
            jobs=JobRegistry(),
            ingest_runner=runner,
        )
        try:
            yield
        finally:
            if engine is not None:
                await engine.dispose()

    app = FastAPI(title="VeriClause", version="0.2.0", lifespan=lifespan)

    def services_of(request: Request) -> Services:
        return request.app.state.services  # type: ignore[no-any-return]

    @app.exception_handler(LLMError)
    async def _llm_error(_: Request, exc: LLMError) -> JSONResponse:
        logger.error("LLM failure: %s", exc)
        return JSONResponse(status_code=502, content={"detail": f"language model unavailable or invalid: {exc}"})

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    # ------------------------------------------------------------------ documents

    @app.post("/documents", status_code=202, response_model=UploadAccepted)
    async def upload_document(
        request: Request,
        background: BackgroundTasks,
        file: UploadFile = File(...),
        document_id: str | None = Form(default=None),
        force: bool = Form(default=False),
    ) -> UploadAccepted:
        svc = services_of(request)
        limit = svc.settings.max_upload_mb * 1024 * 1024
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(status_code=413, detail=f"file exceeds {svc.settings.max_upload_mb} MB limit")
        if b"%PDF-" not in data[:1024]:
            raise HTTPException(status_code=415, detail="only PDF files are accepted")
        sha = sha256_hex(data)
        doc_id = document_id or default_document_id(sha)
        if not _DOC_ID_RE.match(doc_id):
            raise HTTPException(status_code=422, detail="document_id may contain only letters, digits, _ . -")
        if svc.jobs.is_active(doc_id):
            raise HTTPException(status_code=409, detail=f"document {doc_id!r} is already being ingested")

        filename = _safe_filename(file.filename)
        upload_dir = Path("data/uploads")
        upload_dir.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread((upload_dir / f"{doc_id}.pdf").write_bytes, data)
        tmp_dir = Path(tempfile.mkdtemp(prefix="vericlause_"))
        path = tmp_dir / filename
        await asyncio.to_thread(path.write_bytes, data)
        svc.jobs.start(doc_id, filename)
        background.add_task(_run_ingest, svc, tmp_dir, path, doc_id, force)
        return UploadAccepted(document_id=doc_id, doc_sha256=sha, filename=filename)

    @app.get("/documents", response_model=list[DocumentInfo])
    async def list_documents(request: Request) -> list[DocumentInfo]:
        return await services_of(request).catalog.list_documents()

    @app.get("/documents/{document_id}", response_model=DocumentStatus)
    async def document_status(document_id: str, request: Request) -> DocumentStatus:
        svc = services_of(request)
        job = svc.jobs.get(document_id)
        info = await svc.catalog.get_document(document_id)
        if job is None and info is None:
            raise HTTPException(status_code=404, detail=f"unknown document {document_id!r}")
        if job is not None and job.state == "processing":
            return DocumentStatus(document_id=document_id, status="processing", filename=job.filename)
        if job is not None and job.state == "failed":
            return DocumentStatus(
                document_id=document_id,
                status="failed",
                filename=job.filename,
                error=job.error,
                page_count=info.page_count if info else None,
                chunk_count=info.chunk_count if info else None,
                doc_sha256=info.doc_sha256 if info else None,
            )
        assert info is not None or job is not None
        return DocumentStatus(
            document_id=document_id,
            status="completed",
            filename=info.filename if info else (job.filename if job else None),
            page_count=info.page_count if info else (job.page_count if job else None),
            chunk_count=info.chunk_count if info else (job.chunk_count if job else None),
            doc_sha256=info.doc_sha256 if info else None,
        )

    @app.get("/documents/{document_id}/pdf")
    async def get_document_pdf(document_id: str, request: Request) -> FileResponse:
        svc = services_of(request)
        info = await svc.catalog.get_document(document_id)
        if info is None:
            raise HTTPException(status_code=404, detail=f"unknown document {document_id!r}")
        candidates = [
            Path("data/uploads") / f"{document_id}.pdf",
            Path("samples") / info.filename,
        ]
        if document_id == "doc_001":
            candidates.append(Path("samples/sample_msa.pdf"))
        for pdf_path in candidates:
            if pdf_path.is_file():
                return FileResponse(pdf_path, media_type="application/pdf", filename=info.filename)
        raise HTTPException(status_code=404, detail="PDF binary not found on disk")

    # ------------------------------------------------------------------ query / compare

    @app.post("/query", response_model=QueryResponse)
    async def query(body: QueryRequest, request: Request) -> QueryResponse:
        svc = services_of(request)
        if body.document_ids:
            known = await svc.catalog.get_names(body.document_ids)
            missing = [d for d in body.document_ids if d not in known]
            if missing:
                raise HTTPException(status_code=404, detail=f"unknown document_ids: {missing}")
        return await svc.qa.answer(body.question, body.document_ids)

    @app.post(
        "/compare",
        response_model=CompareResponse,
        responses={422: {"description": "Validation error, or abstention (detail.status == 'abstained')"}},
    )
    async def compare(body: CompareRequest, request: Request) -> CompareResponse:
        svc = services_of(request)
        if body.clause_type not in CLAUSE_TYPES:
            raise HTTPException(
                status_code=422,
                detail=f"unsupported clause_type {body.clause_type!r}; supported: {sorted(CLAUSE_TYPES)}",
            )
        ids = [body.document_id_a, body.document_id_b]
        known = await svc.catalog.get_names(ids)
        missing = [d for d in ids if d not in known]
        if missing:
            raise HTTPException(status_code=404, detail=f"unknown document_ids: {missing}")
        try:
            return await svc.qa.compare(body.document_id_a, body.document_id_b, body.clause_type)
        except ComparisonAbstained as exc:
            detail = CompareAbstention(abstention_reason=exc.reason, clause_type=exc.clause_type)
            raise HTTPException(status_code=422, detail=detail.model_dump()) from exc

    return app
