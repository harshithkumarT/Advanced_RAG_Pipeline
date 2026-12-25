"""HTTP API: streamed chat, document management, feedback, health."""

import json
import logging
import re
import threading
import time
import unicodedata
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from app.api.jobs import Job, JobRunner
from app.config import Settings, get_settings
from app.generation.llm import GenerationError
from app.models import DocumentRecord

log = logging.getLogger("ragdocs")

_UNSAFE = re.compile(r"[^\w. -]")  # \w is Unicode-aware: names in any script survive
_MULTIPART_OVERHEAD = 1 << 20
_READ_BLOCK = 1 << 20


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class Filters(BaseModel):
    category: str | None = Field(default=None, max_length=100)
    doc_id: str | None = Field(default=None, max_length=64)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[Turn] = Field(default_factory=list, max_length=20)
    filters: Filters | None = None

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()


class Feedback(BaseModel):
    trace_id: str = Field(min_length=1, max_length=64)
    rating: Literal["up", "down"]
    question: str = Field(max_length=2000)
    comment: str | None = Field(default=None, max_length=1000)


def safe_file_name(name: str) -> str:
    """A bare file name that cannot leave the uploads folder."""
    base = re.split(r"[\\/]", unicodedata.normalize("NFKC", name))[-1]
    base = _UNSAFE.sub("_", base).strip(" .")
    stem = base[:-4] if base.lower().endswith(".pdf") else base
    stem = stem.strip(" .")[:120] or "document"
    return f"{stem}.pdf"


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _configure_logging() -> None:
    if log.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


def _log(event: str, **fields) -> None:
    log.info(json.dumps({"at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "event": event, **fields}))


class _Components:
    """Builds the pipeline on first use, so importing the app stays cheap."""

    def __init__(self, settings: Settings, pipeline=None, index=None):
        self.settings = settings
        self._pipeline = pipeline
        self._index = index
        self._lock = threading.Lock()

    def _ensure(self) -> None:
        if self._pipeline is not None and self._index is not None:
            return
        with self._lock:
            if self._pipeline is None or self._index is None:
                from app.pipeline import build_pipeline

                self._pipeline, self._index = build_pipeline(self.settings)

    @property
    def pipeline(self):
        self._ensure()
        return self._pipeline

    @property
    def index(self):
        self._ensure()
        return self._index


def create_app(settings: Settings | None = None, pipeline=None, index=None) -> FastAPI:
    settings = settings or get_settings()
    parts = _Components(settings, pipeline, index)
    jobs = JobRunner()
    _configure_logging()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Load the models before accepting traffic: the server only starts listening
        # (and the container only turns healthy) once a question can be answered fast.
        started = time.perf_counter()
        await run_in_threadpool(lambda: parts.pipeline.retriever.warm())
        settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        _log("ready", warmup_ms=round((time.perf_counter() - started) * 1000))
        yield
        jobs.shutdown()

    app = FastAPI(title="Internal Docs Assistant", version="1.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        started = time.perf_counter()
        trace_id = uuid.uuid4().hex
        request.state.trace_id = trace_id

        # Refuse an oversized upload from its declared size, before the body is read.
        if request.method == "POST" and request.url.path == "/api/documents":
            declared = request.headers.get("content-length", "")
            if declared.isdigit() and int(declared) > settings.max_upload_mb * 1024 * 1024 + _MULTIPART_OVERHEAD:
                _log("request", trace_id=trace_id, method="POST", path=request.url.path, status=413, duration_ms=0)
                return JSONResponse(
                    {"detail": f"The file is larger than {settings.max_upload_mb} MB."},
                    status_code=413, headers={"X-Trace-Id": trace_id},
                )
        try:
            response = await call_next(request)
        except Exception:
            _log("request", trace_id=trace_id, path=request.url.path, status=500,
                 duration_ms=round((time.perf_counter() - started) * 1000))
            raise
        response.headers["X-Trace-Id"] = trace_id
        _log("request", trace_id=trace_id, method=request.method, path=request.url.path,
             status=response.status_code, duration_ms=round((time.perf_counter() - started) * 1000))
        return response

    @app.get("/api/health")
    def health() -> dict:
        index = parts.index
        documents = [d for d in index.catalog.list_documents() if d.status == "indexed"]
        return {
            "status": "ok",
            "documents": len(documents),
            "chunks": index.vector_store.count(),
            "llm_configured": bool(settings.gemini_api_key),
        }

    @app.post("/api/chat")
    def chat(body: ChatRequest, request: Request) -> StreamingResponse:
        trace_id = request.state.trace_id
        history = [turn.model_dump() for turn in body.history]
        filters = body.filters.model_dump(exclude_none=True) if body.filters else None

        def stream():
            yield _sse("trace", {"trace_id": trace_id})
            try:
                for event in parts.pipeline.run(body.question, history, filters):
                    if event["type"] == "answer":
                        answer = event["answer"]
                        _log("chat", trace_id=trace_id, abstained=event["abstained"],
                             answerable=answer["answerable"], claims=len(answer["claims"]),
                             top_score=event["top_score"], timings_ms=event["timings_ms"])
                        yield _sse("answer", {"answer": answer, "query": event["query"],
                                              "timings_ms": event["timings_ms"]})
                    else:
                        yield _sse("status", {k: v for k, v in event.items() if k != "type"})
            except GenerationError as exc:
                _log("chat_error", trace_id=trace_id, kind="generation", detail=str(exc))
                yield _sse("error", {"message": str(exc)})
            except Exception:
                log.exception("chat failed (trace %s)", trace_id)
                yield _sse("error", {"message": "Something went wrong while answering. Please try again."})
            yield _sse("done", {})

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/documents")
    def list_documents() -> list[DocumentRecord]:
        waiting = [
            DocumentRecord(
                doc_id=f"job-{job.job_id}", file_name=job.file_name or "", sha256="", pages=0, chunks=0,
                status="pending", indexed_at=job.created_at,
            )
            for job in jobs.pending("upload")
        ]
        return waiting + parts.index.catalog.list_documents()

    @app.get("/api/documents/jobs/{job_id}")
    def get_job(job_id: str) -> Job:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "No such job.")
        return job

    @app.post("/api/documents", status_code=202)
    def upload_document(file: UploadFile = File(...)) -> Job:
        """Store the upload and index it in the background; poll the returned job."""
        original = file.filename or ""
        if not original.lower().endswith(".pdf"):
            raise HTTPException(400, "Only PDF files can be uploaded.")
        limit = settings.max_upload_mb * 1024 * 1024
        name = safe_file_name(original)
        settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        target = settings.uploads_dir / name
        incoming = settings.uploads_dir / f".{uuid.uuid4().hex}.part"

        try:
            size = 0
            with open(incoming, "wb") as out:
                first = True
                while block := file.file.read(_READ_BLOCK):
                    if first and not block.startswith(b"%PDF-"):
                        raise HTTPException(400, "This file is not a PDF.")
                    first = False
                    size += len(block)
                    if size > limit:
                        raise HTTPException(413, f"The file is larger than {settings.max_upload_mb} MB.")
                    out.write(block)
            if size == 0:
                raise HTTPException(400, "The file is empty.")
        except BaseException:
            incoming.unlink(missing_ok=True)
            raise

        def index_upload() -> dict:
            try:
                # Index first; the stored copy is replaced only by a version that works.
                record = parts.index.ingest_file(incoming, file_name=name)
                if record.status == "indexed":
                    incoming.replace(target)
                return {"record": record}
            finally:
                incoming.unlink(missing_ok=True)

        return jobs.submit("upload", index_upload, file_name=name)

    @app.delete("/api/documents/{doc_id}", status_code=204)
    def delete_document(doc_id: str) -> Response:
        record = parts.index.catalog.get_document(doc_id)
        if record is None or not parts.index.delete(doc_id):
            raise HTTPException(404, "No such document.")
        (settings.uploads_dir / safe_file_name(record.file_name)).unlink(missing_ok=True)
        return Response(status_code=204)

    @app.post("/api/documents/reindex", status_code=202)
    def reindex() -> Job:
        """Bring the index in line with the PDFs on disk, in the background."""
        settings.uploads_dir.mkdir(parents=True, exist_ok=True)

        def work() -> dict:
            return {"records": parts.index.reindex_all([settings.data_dir, settings.uploads_dir], prune=True)}

        return jobs.submit("reindex", work)

    feedback_lock = threading.Lock()

    @app.post("/api/feedback", status_code=204)
    def feedback(body: Feedback) -> Response:
        line = json.dumps(
            {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **body.model_dump()},
            ensure_ascii=False,
        )
        settings.storage_dir.mkdir(parents=True, exist_ok=True)
        with feedback_lock, open(settings.feedback_path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        return Response(status_code=204)

    return app


app = create_app()
