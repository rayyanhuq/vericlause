[![CI](https://github.com/rayyanhuq/vericlause/actions/workflows/ci.yml/badge.svg)](https://github.com/rayyanhuq/vericlause/actions/workflows/ci.yml)

# VeriClause â€” Evidence-First Contract Intelligence & Verification Platform

VeriClause is a contract analysis and clause comparison platform built around **verifiable citations and calibrated abstention**. Every claim is validated server-side with verbatim substring matching, numeric cross-checks, and bounding-box coordinates mapped onto the source PDF.

## Pipeline & Guardrails

1. **Layout-Aware Ingestion:** PyMuPDF extracts section hierarchy, filters running headers/footers, and stores character offsets and PDF bounding boxes in PostgreSQL 16 + `pgvector` 0.8.0.
2. **Hybrid Retrieval + Reranking:** Combines `pgvector` HNSW cosine search and BM25 via Reciprocal Rank Fusion (`RRF`), then scores candidates with `BAAI/bge-reranker-large`.
3. **Calibrated Abstention Gate:** Queries whose top `rerank_logit` falls below `VERICLAUSE_ABSTAIN_LOGIT_THRESHOLD` (`-0.96`) short-circuit before calling the LLM, returning `status: "abstained"`.
4. **Prompt Isolation & Deterministic Verification:** Contract passages are wrapped in `<untrusted_contract_evidence>` tags; post-generation checks verify verbatim quotes, numeric consistency, and rule-based clause diffs (`/compare`).
## Verified Benchmarks (`samples/sample_msa.pdf`)
- **Retrieval (`vericlause verify`):** `hit@1 = 1.00`, `hit@5 = 1.00`, `MRR = 1.000`
- **Abstention Calibration (`vericlause calibrate`):** Answerable min `+1.641` vs. unanswerable max `-3.560` (`5.202` margin, threshold `-0.96`)
- **Automated Test Suite (`pytest`):** `88 passed` offline

## Quickstart

### Local Development
```bash
docker compose up -d postgres
python -m venv .venv && .venv\Scripts\activate
pip install -e ".[dev]" && cp .env.example .env
python -m vericlause ingest samples/sample_msa.pdf --document-id doc_001
python -m vericlause serve
```
Frontend (second terminal): `cd frontend && npm install && npm run dev`

### Full-Stack Docker Compose
```bash
cp .env.example .env && docker compose up --build -d
docker compose exec api python -m vericlause ingest samples/sample_msa.pdf --document-id doc_001
```
Open `http://localhost:3000` for the web UI or `http://localhost:8000/docs` for OpenAPI docs.

## Verification UI
![Evidence Highlight](docs/evidence-highlight.png)
![Calibrated Abstention](docs/calibrated-abstention.jpg)
