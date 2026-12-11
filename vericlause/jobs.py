"""In-memory ingestion job registry (single-process; no external queue)."""

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel

JobState = Literal["processing", "completed", "failed"]


class JobRecord(BaseModel):
    document_id: str
    filename: str
    state: JobState
    error: str | None = None
    chunk_count: int | None = None
    page_count: int | None = None
    started_at: datetime
    finished_at: datetime | None = None


class JobRegistry:
    def __init__(self, max_jobs: int = 500) -> None:
        self._jobs: OrderedDict[str, JobRecord] = OrderedDict()
        self._max = max_jobs

    def start(self, document_id: str, filename: str) -> JobRecord:
        record = JobRecord(
            document_id=document_id, filename=filename, state="processing", started_at=datetime.now(timezone.utc)
        )
        self._jobs[document_id] = record
        self._jobs.move_to_end(document_id)
        while len(self._jobs) > self._max:
            self._jobs.popitem(last=False)
        return record

    def is_active(self, document_id: str) -> bool:
        job = self._jobs.get(document_id)
        return job is not None and job.state == "processing"

    def get(self, document_id: str) -> JobRecord | None:
        return self._jobs.get(document_id)

    def complete(self, document_id: str, *, chunk_count: int, page_count: int) -> None:
        job = self._jobs.get(document_id)
        if job is not None:
            self._jobs[document_id] = job.model_copy(
                update={
                    "state": "completed",
                    "chunk_count": chunk_count,
                    "page_count": page_count,
                    "finished_at": datetime.now(timezone.utc),
                }
            )

    def fail(self, document_id: str, error: str) -> None:
        job = self._jobs.get(document_id)
        if job is not None:
            self._jobs[document_id] = job.model_copy(
                update={"state": "failed", "error": error[:500], "finished_at": datetime.now(timezone.utc)}
            )
