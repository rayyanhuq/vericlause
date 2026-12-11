"""Cross-encoder reranking with BAAI/bge-reranker-large, exposing raw logits and sigmoid scores."""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .config import Settings
from .devices import resolve_device


@dataclass(frozen=True, slots=True)
class RerankScore:
    logit: float
    score: float  # sigmoid(logit)


def sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


class Reranker:
    """Loads the model through ``transformers`` directly so the *raw* logit is available
    (``CrossEncoder.predict`` applies a sigmoid by default and its knobs differ across versions)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._tokenizer: Any = None
        self._model: Any = None
        self._device = "cpu"
        self._lock = threading.Lock()

    def _load(self) -> tuple[Any, Any]:
        with self._lock:
            if self._model is None:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                self._device = resolve_device(self._settings.device)
                tokenizer = AutoTokenizer.from_pretrained(self._settings.reranker_model)
                model = AutoModelForSequenceClassification.from_pretrained(self._settings.reranker_model)
                if self._device == "cuda":
                    model = model.half()
                model = model.to(self._device).eval()
                self._tokenizer, self._model = tokenizer, model
                _ = torch  # imported for early failure if torch is missing
            return self._tokenizer, self._model

    def score(self, query: str, passages: Sequence[str]) -> list[RerankScore]:
        """Blocking. Returns one :class:`RerankScore` per passage, in input order."""
        if not passages:
            return []
        import torch

        tokenizer, model = self._load()
        results: list[RerankScore] = []
        batch = self._settings.rerank_batch_size
        with torch.inference_mode():
            for i in range(0, len(passages), batch):
                chunk = list(passages[i : i + batch])
                enc = tokenizer(
                    [query] * len(chunk),
                    chunk,
                    padding=True,
                    truncation="only_second",
                    max_length=self._settings.rerank_max_length,
                    return_tensors="pt",
                ).to(self._device)
                logits = model(**enc, return_dict=True).logits.view(-1).float().cpu().tolist()
                results.extend(RerankScore(logit=float(x), score=sigmoid(float(x))) for x in logits)
        return results
