"""Compute-device resolution shared by the embedder and the reranker."""

from __future__ import annotations

from typing import Literal


def resolve_device(requested: Literal["auto", "cpu", "cuda", "mps"]) -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
