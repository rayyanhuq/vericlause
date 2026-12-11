"""Calibration of the abstention threshold on rerank_logit from labelled answerable / unanswerable queries."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, Field


class CalibrationCase(BaseModel):
    query: str = Field(min_length=1)
    #: True if the corpus contains the answer, False if the system should abstain.
    answerable: bool
    document_id: str | None = None


class CalibrationReport(BaseModel):
    threshold: float
    n_answerable: int
    n_unanswerable: int
    answerable_min_logit: float
    unanswerable_max_logit: float
    #: answerable_min - unanswerable_max; > 0 means the classes are perfectly separable.
    margin: float
    separable: bool
    note: str


def recommend_threshold(answerable_top_logits: Sequence[float], unanswerable_top_logits: Sequence[float]) -> CalibrationReport:
    """Pick the abstention threshold.

    Separable: midpoint of the gap (maximizes margin on both sides). Not separable: sit just above the
    highest unanswerable logit — precision-first, so no calibration query is answered wrongly, at the cost
    of abstaining on some answerable ones.
    """
    if not answerable_top_logits or not unanswerable_top_logits:
        raise ValueError("calibration needs at least one answerable and one unanswerable case with results")
    pos_min = min(answerable_top_logits)
    neg_max = max(unanswerable_top_logits)
    margin = pos_min - neg_max
    if margin > 0:
        threshold = (pos_min + neg_max) / 2.0
        note = "classes are separable; threshold is the midpoint of the gap"
    else:
        threshold = neg_max + 0.01
        note = (
            "classes overlap; threshold set just above the highest unanswerable logit (precision-first). "
            "Some answerable queries will be abstained — add more/cleaner calibration cases or improve retrieval."
        )
    return CalibrationReport(
        threshold=round(threshold, 3),
        n_answerable=len(answerable_top_logits),
        n_unanswerable=len(unanswerable_top_logits),
        answerable_min_logit=round(pos_min, 3),
        unanswerable_max_logit=round(neg_max, 3),
        margin=round(margin, 3),
        separable=margin > 0,
        note=note,
    )
