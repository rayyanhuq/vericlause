"""Runtime configuration (environment / .env driven, Pydantic v2 settings)."""

from __future__ import annotations

from functools import lru_cache
from typing import Final, Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

#: Output dimensionality of BAAI/bge-large-en-v1.5. Baked into the pgvector column type.
EMBEDDING_DIM: Final[int] = 1024

#: Instruction BGE v1.5 recommends prepending to *queries* (not passages) for retrieval.
BGE_QUERY_INSTRUCTION: Final[str] = "Represent this sentence for searching relevant passages: "


class Settings(BaseSettings):
    """All tunables for Milestone 1. Override with ``VERICLAUSE_<NAME>`` env vars or ``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="VERICLAUSE_",
        extra="ignore",
    )

    # --- Storage -----------------------------------------------------------------------
    database_url: str = "postgresql+asyncpg://vericlause:vericlause@localhost:5432/vericlause"
    db_pool_size: int = Field(default=5, ge=1, le=64)

    # --- Models ------------------------------------------------------------------------
    embedding_model: str = "BAAI/bge-large-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-large"
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    embed_batch_size: int = Field(default=16, ge=1, le=256)
    rerank_batch_size: int = Field(default=8, ge=1, le=128)
    rerank_max_length: int = Field(default=512, ge=64, le=512)

    # --- Parsing -----------------------------------------------------------------------
    chunk_max_chars: int = Field(default=1800, ge=300, le=6000)

    # --- Retrieval ---------------------------------------------------------------------
    dense_top_k: int = Field(default=25, ge=1, le=200)
    sparse_top_k: int = Field(default=25, ge=1, le=200)
    rrf_k: int = Field(default=60, ge=1)
    rerank_candidates: int = Field(default=25, ge=1, le=200)
    final_top_k: int = Field(default=5, ge=1, le=50)
    hnsw_ef_search: int = Field(default=100, ge=25, le=1000)
    #: Requires pgvector >= 0.8 (the bundled docker-compose image pins 0.8.0). Keeps
    #: document-scoped dense queries from silently returning fewer than ``dense_top_k`` rows.
    hnsw_iterative_scan: bool = True

    # --- LLM (OpenAI-compatible; default endpoint is Google AI Studio) ---------------------
    llm_api_key: str = ""
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    llm_model: str = "gemini-2.5-flash"
    #: Deterministic offline generator (no network) for tests and demos.
    llm_mock: bool = False
    llm_timeout_s: float = Field(default=60.0, gt=0)
    #: Generous on purpose: reasoning models spend completion tokens on hidden thinking.
    llm_max_tokens: int = Field(default=4096, ge=256)
    llm_json_mode: bool = True

    # --- Evidence verification & abstention ---------------------------------------------
    #: Minimum top rerank_logit required to answer. Calibrate with `vericlause calibrate`.
    #: Default sits mid-gap of the verified Milestone 1 run (positives >= +1.64, negatives <= -3.50).
    abstain_logit_threshold: float = -1.0
    qa_max_evidence: int = Field(default=5, ge=1, le=20)
    compare_evidence_per_doc: int = Field(default=3, ge=1, le=10)
    min_quote_words: int = Field(default=4, ge=1)
    verify_numbers: bool = True

    # --- API ------------------------------------------------------------------------------
    max_upload_mb: int = Field(default=50, ge=1, le=500)
    api_warmup: bool = True

    log_level: str = "INFO"

    @model_validator(mode="after")
    def _check_consistency(self) -> "Settings":
        if self.final_top_k > self.rerank_candidates:
            raise ValueError("final_top_k must be <= rerank_candidates")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide cached settings instance."""
    return Settings()
