"""Run indexing work after the request has returned, one job at a time."""

import logging
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel

from app.models import DocumentRecord

log = logging.getLogger("ragdocs")

KEEP_FINISHED = 200
CRASH_MESSAGE = "Indexing failed unexpectedly. Please try again."


class Job(BaseModel):
    job_id: str
    kind: Literal["upload", "reindex"]
    status: Literal["pending", "done", "failed"] = "pending"
    file_name: str | None = None
    created_at: str
    record: DocumentRecord | None = None  # upload: the resulting document (it may itself be "failed")
    records: list[DocumentRecord] | None = None  # reindex: every file that was looked at
    error: str | None = None  # set only when the job itself crashed


class JobRunner:
    """A single worker: indexing is CPU-bound and writers take turns anyway.
    Jobs live in memory; a restart forgets them, and the files they were indexing
    are picked up by the next re-index."""

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="indexing")
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._lock = threading.Lock()

    def submit(self, kind: str, work: Callable[[], dict], file_name: str | None = None) -> Job:
        """`work` returns the fields to set on the finished job ({"record": ...} or {"records": ...})."""
        job = Job(
            job_id=uuid.uuid4().hex, kind=kind, file_name=file_name,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        with self._lock:
            self._jobs[job.job_id] = job
            self._trim()
        self._executor.submit(self._run, job.job_id, work)
        return job.model_copy()

    def _run(self, job_id: str, work: Callable[[], dict]) -> None:
        try:
            update = {"status": "done", **work()}
        except Exception:
            log.exception("indexing job %s crashed", job_id)
            update = {"status": "failed", "error": CRASH_MESSAGE}
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id] = self._jobs[job_id].model_copy(update=update)

    def _trim(self) -> None:
        finished = [job_id for job_id, job in self._jobs.items() if job.status != "pending"]
        for job_id in finished[: max(0, len(finished) - KEEP_FINISHED)]:
            del self._jobs[job_id]

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy() if job else None

    def pending(self, kind: str | None = None) -> list[Job]:
        with self._lock:
            return [j.model_copy() for j in self._jobs.values() if j.status == "pending" and kind in (None, j.kind)]

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
