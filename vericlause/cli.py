"""Command-line interface: init-db | parse | ingest | list | chunks | search | verify | calibrate | serve."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field, TypeAdapter
from sqlalchemy import func, select

from .calibration import CalibrationCase, recommend_threshold
from .config import Settings, get_settings
from .db import ChunkRow, DocumentRow, chunk_row_to_record, init_db, make_engine, make_session_factory
from .embeddings import Embedder
from .ingest import IngestConflictError, ingest_pdf
from .models import RetrievalResult
from .parser import ParserConfig, ParserError, parse_pdf_file
from .reranker import Reranker
from .retrieval import HybridRetriever

_CLAUSE_NUM_RE = re.compile(r"^\d+(?:\.\d+)*")


class RetrievalCase(BaseModel):
    query: str = Field(min_length=1)
    expect_clause: str = Field(min_length=1, description="clause number such as '2.2' or '8.2.1'")
    document_id: str | None = None


def _clause_number(section_path: list[str]) -> str | None:
    if not section_path:
        return None
    match = _CLAUSE_NUM_RE.match(section_path[-1])
    return match.group(0) if match else None


def _snippet(text: str, width: int = 170) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 1] + "…"


def _print_result(result: RetrievalResult) -> None:
    print(f"\nQuery: {result.query}")
    print(
        f"  dense={len(result.dense_ids)} sparse={len(result.sparse_ids)} "
        f"fused={len(result.fused_ids)}  ({result.elapsed_ms:.0f} ms)"
    )
    if not result.hits:
        print("  (no results)")
        return
    for hit in result.hits:
        c = hit.chunk
        pages = f"p{c.page_start}" if c.page_start == c.page_end else f"p{c.page_start}-{c.page_end}"
        dense = f"{hit.dense_rank}" if hit.dense_rank else "-"
        sparse = f"{hit.sparse_rank}" if hit.sparse_rank else "-"
        print(
            f"  #{hit.final_rank}  logit={hit.rerank_logit:+.3f}  score={hit.rerank_score:.4f}  "
            f"rrf={hit.rrf_score:.4f}  dense_rank={dense}  sparse_rank={sparse}"
        )
        print(f"      {c.chunk_id}  {pages}  chars[{c.char_start}:{c.char_end}]")
        print(f"      {' > '.join(c.section_path)}")
        print(f"      {_snippet(c.content)}")


def _build_retriever(settings: Settings):  # type: ignore[no-untyped-def]
    engine = make_engine(settings)
    sessions = make_session_factory(engine)
    retriever = HybridRetriever(sessions, Embedder(settings), Reranker(settings), settings)
    return engine, sessions, retriever


# ---------------------------------------------------------------------------------- commands


async def _cmd_init_db(args: argparse.Namespace, settings: Settings) -> int:
    engine = make_engine(settings)
    try:
        await init_db(engine)
    finally:
        await engine.dispose()
    print("database initialised (pgvector extension, tables, HNSW index)")
    return 0


def _cmd_parse(args: argparse.Namespace, settings: Settings) -> int:
    """Offline: parse a PDF and print chunk records — no database or models needed."""
    parsed = parse_pdf_file(
        args.pdf, document_id=args.document_id, config=ParserConfig(max_chunk_chars=settings.chunk_max_chars)
    )
    if args.json:
        print(json.dumps([c.model_dump(mode="json") for c in parsed.chunks], indent=2, ensure_ascii=False))
    else:
        print(f"{parsed.document_id}  sha256={parsed.doc_sha256[:16]}…  pages={parsed.page_count}  chunks={len(parsed.chunks)}")
        for c in parsed.chunks:
            pages = f"p{c.page_start}" if c.page_start == c.page_end else f"p{c.page_start}-{c.page_end}"
            print(f"  {c.chunk_id}  {pages:<7} {len(c.content):>5} chars  {' > '.join(c.section_path)}")
    return 0


async def _cmd_ingest(args: argparse.Namespace, settings: Settings) -> int:
    engine = make_engine(settings)
    sessions = make_session_factory(engine)
    try:
        await init_db(engine)
        result = await ingest_pdf(
            args.pdf,
            session_factory=sessions,
            embedder=Embedder(settings),
            settings=settings,
            document_id=args.document_id,
            force=args.force,
        )
    finally:
        await engine.dispose()
    print(json.dumps(result.model_dump(mode="json"), indent=2))
    return 0


async def _cmd_list(args: argparse.Namespace, settings: Settings) -> int:
    engine = make_engine(settings)
    sessions = make_session_factory(engine)
    try:
        async with sessions() as session:
            rows = (
                await session.execute(
                    select(
                        DocumentRow.document_id,
                        DocumentRow.filename,
                        DocumentRow.page_count,
                        DocumentRow.doc_sha256,
                        func.count(ChunkRow.chunk_id),
                    )
                    .join(ChunkRow, ChunkRow.document_id == DocumentRow.document_id, isouter=True)
                    .group_by(DocumentRow.document_id)
                    .order_by(DocumentRow.document_id)
                )
            ).all()
    finally:
        await engine.dispose()
    if not rows:
        print("(no documents)")
    for doc_id, filename, pages, sha, n in rows:
        print(f"{doc_id}  {filename}  pages={pages}  chunks={n}  sha256={sha[:16]}…")
    return 0


async def _cmd_chunks(args: argparse.Namespace, settings: Settings) -> int:
    engine = make_engine(settings)
    sessions = make_session_factory(engine)
    try:
        async with sessions() as session:
            stmt = (
                select(ChunkRow)
                .where(ChunkRow.document_id == args.document_id)
                .order_by(ChunkRow.ordinal)
                .limit(args.limit)
            )
            records = [chunk_row_to_record(r) for r in (await session.execute(stmt)).scalars()]
    finally:
        await engine.dispose()
    print(json.dumps([r.model_dump(mode="json") for r in records], indent=2, ensure_ascii=False))
    return 0


async def _cmd_search(args: argparse.Namespace, settings: Settings) -> int:
    engine, _, retriever = _build_retriever(settings)
    try:
        result = await retriever.search(args.query, document_ids=args.document_id or None)
    finally:
        await engine.dispose()
    if args.json:
        print(json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False))
    else:
        _print_result(result)
    return 0


async def _cmd_verify(args: argparse.Namespace, settings: Settings) -> int:
    cases = TypeAdapter(list[RetrievalCase]).validate_json(args.cases.read_text(encoding="utf-8"))
    if not cases:
        print("no cases to run", file=sys.stderr)
        return 2
    engine, _, retriever = _build_retriever(settings)
    top1 = top_k = 0
    reciprocal = 0.0
    try:
        print(f"{'':<4}{'clause':<8}{'rank':<6}{'dense@25':<10}{'sparse@25':<11}{'fused@25':<10}logit(top1)  query")
        for index, case in enumerate(cases, start=1):
            scope = [case.document_id] if case.document_id else (args.document_id or None)
            result = await retriever.search(case.query, document_ids=scope)

            stage_ids = list({*result.dense_ids, *result.sparse_ids, *result.fused_ids})
            labels = {cid: _clause_number(rec.section_path) for cid, rec in (await retriever.fetch_chunks(stage_ids)).items()}

            def stage_has(ids: Sequence[str]) -> str:
                return "yes" if any(labels.get(i) == case.expect_clause for i in ids) else "NO"

            rank: int | None = None
            for hit in result.hits:
                if _clause_number(hit.chunk.section_path) == case.expect_clause:
                    rank = hit.final_rank
                    break
            top1 += rank == 1
            top_k += rank is not None
            reciprocal += 1.0 / rank if rank else 0.0
            top_logit = f"{result.hits[0].rerank_logit:+.2f}" if result.hits else "n/a"
            print(
                f"{index:<4}{case.expect_clause:<8}{(str(rank) if rank else 'MISS'):<6}"
                f"{stage_has(result.dense_ids):<10}{stage_has(result.sparse_ids):<11}"
                f"{stage_has(result.fused_ids[: settings.rerank_candidates]):<10}{top_logit:<12}{case.query}"
            )
    finally:
        await engine.dispose()
    n = len(cases)
    hit_rate = top_k / n
    print(f"\ncases={n}  hit@1={top1 / n:.2f}  hit@{settings.final_top_k}={hit_rate:.2f}  MRR={reciprocal / n:.3f}")
    ok = hit_rate >= args.min_hit_rate
    print(f"{'PASS' if ok else 'FAIL'} (required hit@{settings.final_top_k} >= {args.min_hit_rate:.2f})")
    return 0 if ok else 1


async def _cmd_calibrate(args: argparse.Namespace, settings: Settings) -> int:
    cases = TypeAdapter(list[CalibrationCase]).validate_json(args.cases.read_text(encoding="utf-8"))
    engine, _, retriever = _build_retriever(settings)
    answerable: list[float] = []
    unanswerable: list[float] = []
    try:
        print(f"{'label':<13}{'top logit':<11}query")
        for case in cases:
            scope = [case.document_id] if case.document_id else (args.document_id or None)
            result = await retriever.search(case.query, document_ids=scope)
            if not result.hits:
                print(f"{'answerable' if case.answerable else 'unanswerable':<13}{'(no hits)':<11}{case.query}")
                if case.answerable:
                    print("  ! an answerable case returned no hits — fix retrieval before calibrating", file=sys.stderr)
                continue
            logit = result.hits[0].rerank_logit
            (answerable if case.answerable else unanswerable).append(logit)
            print(f"{'answerable' if case.answerable else 'unanswerable':<13}{logit:<+11.3f}{case.query}")
    finally:
        await engine.dispose()
    report = recommend_threshold(answerable, unanswerable)
    print("\n" + json.dumps(report.model_dump(), indent=2))
    print(f"\nSet in .env:\nVERICLAUSE_ABSTAIN_LOGIT_THRESHOLD={report.threshold}")
    return 0 if report.separable else 1


def _cmd_serve(args: argparse.Namespace, settings: Settings) -> int:
    import uvicorn

    uvicorn.run(
        "vericlause.api:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        log_level=settings.log_level.lower(),
    )
    return 0


# ---------------------------------------------------------------------------------- entrypoint


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vericlause", description="VeriClause Milestone 1 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="create the pgvector extension, tables and HNSW index")

    p = sub.add_parser("parse", help="offline: parse a PDF and print chunks (no DB / models)")
    p.add_argument("pdf", type=Path)
    p.add_argument("--document-id")
    p.add_argument("--json", action="store_true", help="emit the full chunk records as JSON")

    p = sub.add_parser("ingest", help="parse, embed and store a PDF")
    p.add_argument("pdf", type=Path)
    p.add_argument("--document-id", help="default: doc_<first 12 hex of sha256>")
    p.add_argument("--force", action="store_true", help="replace an existing document")

    sub.add_parser("list", help="list ingested documents")

    p = sub.add_parser("chunks", help="print stored chunk records as JSON")
    p.add_argument("document_id")
    p.add_argument("--limit", type=int, default=1000)

    p = sub.add_parser("search", help="hybrid retrieval for one query")
    p.add_argument("query")
    p.add_argument("-d", "--document-id", action="append", help="restrict to a document (repeatable)")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("verify", help="run labelled retrieval cases and report hit@k / MRR")
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("-d", "--document-id", action="append", help="default scope for cases without document_id")
    p.add_argument("--min-hit-rate", type=float, default=1.0)
    p = sub.add_parser("calibrate", help="derive the abstention threshold from answerable/unanswerable queries")
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("-d", "--document-id", action="append")

    p = sub.add_parser("serve", help="run the FastAPI server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    settings = get_settings()
    logging.basicConfig(level=settings.log_level.upper(), format="%(levelname)s %(name)s: %(message)s")

    try:
        if args.command == "parse":
            code = _cmd_parse(args, settings)
        elif args.command == "serve":
            code = _cmd_serve(args, settings)
        else:
            handler = {
                "init-db": _cmd_init_db,
                "ingest": _cmd_ingest,
                "list": _cmd_list,
                "chunks": _cmd_chunks,
                "search": _cmd_search,
                "verify": _cmd_verify,
                "calibrate": _cmd_calibrate,
            }[args.command]
            code = asyncio.run(handler(args, settings))
    except (ParserError, IngestConflictError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        code = 2
    sys.exit(code)


if __name__ == "__main__":
    main()
