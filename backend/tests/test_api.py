import json

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.generation.llm import GenerationError
from app.pipeline import Pipeline
from app.retrieval.retriever import Retriever
from tests.conftest import POLICY_PDF, FakeLLM, FakeReranker
from tests.test_pipeline import quoting_llm


def parse_sse(text):
    events = []
    for block in text.replace("\r\n", "\n").strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.split("\n") if ": " in line)
        events.append((lines["event"], json.loads(lines["data"])))
    return events


@pytest.fixture
def make_client(index_service, tmp_settings):
    def build(llm=None, **overrides):
        settings = tmp_settings.model_copy(update={"abstain_threshold": -1.0, **overrides})
        retriever = Retriever(index_service, index_service.catalog, FakeReranker(), settings)
        pipeline = Pipeline(retriever, llm or FakeLLM(quoting_llm))
        return TestClient(create_app(settings=settings, pipeline=pipeline, index=index_service))

    return build


class Finished:
    """An upload followed to completion: the accepted response plus the final record."""

    def __init__(self, response, job):
        self.status_code = response.status_code
        self.job = job

    def json(self):
        return self.job["record"]


def wait_for(client, job_id, timeout=30):
    import time

    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/documents/jobs/{job_id}").json()
        if job["status"] != "pending":
            return job
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def upload(client, name="policy.pdf", content=None):
    content = POLICY_PDF.read_bytes() if content is None else content
    response = client.post("/api/documents", files={"file": (name, content, "application/pdf")})
    if response.status_code != 202:
        return response
    return Finished(response, wait_for(client, response.json()["job_id"]))


def test_health_reports_counts_and_llm_state(make_client):
    client = make_client()
    upload(client)
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["documents"] == 1 and body["chunks"] > 0
    assert body["llm_configured"] is False


def test_chat_streams_trace_status_answer_done(make_client):
    client = make_client()
    upload(client)
    response = client.post("/api/chat", json={"question": "What are the working hours?"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    names = [name for name, _ in events]
    assert names[0] == "trace" and names[-1] == "done" and "answer" in names and "status" in names
    assert events[0][1]["trace_id"]
    answer = dict(events)["answer"]["answer"]
    assert answer["answerable"] is True and answer["sources"][0]["file_name"] == "policy.pdf"


def test_chat_generation_failure_becomes_error_event_then_done(make_client):
    client = make_client(FakeLLM(GenerationError("GEMINI_API_KEY is not set")))
    upload(client)
    response = client.post("/api/chat", json={"question": "What are the working hours?"})
    assert response.status_code == 200
    events = parse_sse(response.text)
    assert [n for n, _ in events][-2:] == ["error", "done"]
    assert "GEMINI_API_KEY" in events[-2][1]["message"]
    assert "answer" not in [n for n, _ in events]


def test_chat_unexpected_failure_hides_details(make_client):
    client = make_client(FakeLLM(RuntimeError("secret stack detail")))
    upload(client)
    events = parse_sse(client.post("/api/chat", json={"question": "hours?"}).text)
    assert events[-2][0] == "error" and "secret" not in events[-2][1]["message"]


@pytest.mark.parametrize(
    "body",
    [
        {"question": ""},
        {"question": "   "},
        {"question": "x" * 2001},
        {"question": "ok", "history": [{"role": "system", "content": "x"}]},
        {"question": "ok", "history": [{"role": "user", "content": "x"}] * 21},
    ],
)
def test_chat_rejects_invalid_bodies(make_client, body):
    assert make_client().post("/api/chat", json=body).status_code == 422


def test_upload_then_list_then_delete(make_client):
    client = make_client()
    created = upload(client)
    assert created.status_code == 202
    doc = created.json()
    assert doc["status"] == "indexed" and doc["file_name"] == "policy.pdf"
    assert [d["doc_id"] for d in client.get("/api/documents").json()] == [doc["doc_id"]]
    assert client.delete(f"/api/documents/{doc['doc_id']}").status_code == 204
    assert client.get("/api/documents").json() == []
    assert client.delete(f"/api/documents/{doc['doc_id']}").status_code == 404


def test_upload_rejects_non_pdf_bytes_and_wrong_extension(make_client):
    client = make_client()
    assert upload(client, "x.pdf", b"hello").status_code == 400
    assert upload(client, "x.txt").status_code == 400
    assert client.get("/api/documents").json() == []


def test_upload_name_with_path_separators_stays_inside_uploads(make_client, tmp_settings):
    client = make_client()
    response = upload(client, "..\\..\\evil/../x y?.pdf")
    assert response.status_code == 202
    uploads = tmp_settings.storage_dir / "uploads"
    stored = [p.name for p in uploads.iterdir()]
    assert stored == [response.json()["file_name"]]
    assert "/" not in stored[0] and "\\" not in stored[0] and ".." not in stored[0]


def test_upload_over_the_size_limit_is_413(make_client):
    assert upload(make_client(max_upload_mb=0)).status_code == 413


def test_deleting_an_uploaded_document_removes_its_file(make_client, tmp_settings):
    client = make_client()
    doc = upload(client).json()
    client.delete(f"/api/documents/{doc['doc_id']}")
    assert list((tmp_settings.storage_dir / "uploads").iterdir()) == []


def test_feedback_appends_one_json_line(make_client, tmp_settings):
    client = make_client()
    body = {"trace_id": "t-1", "rating": "down", "question": "q", "comment": "wrong page"}
    assert client.post("/api/feedback", json=body).status_code == 204
    assert client.post("/api/feedback", json={**body, "rating": "meh"}).status_code == 422
    lines = (tmp_settings.storage_dir / "feedback.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    saved = json.loads(lines[0])
    assert saved["rating"] == "down" and saved["trace_id"] == "t-1" and saved["at"]


def test_importing_the_app_module_does_not_load_models():
    import subprocess
    import sys

    code = "import sys, app.api.main; print('torch' in sys.modules, 'chromadb' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "False False"


def test_starting_the_server_loads_the_models_before_the_first_question(index_service, tmp_settings):
    class RecordingReranker(FakeReranker):
        warmed = 0

        def warm(self):
            self.warmed += 1

    reranker = RecordingReranker()
    retriever = Retriever(index_service, index_service.catalog, reranker, tmp_settings)
    app = create_app(settings=tmp_settings, pipeline=Pipeline(retriever, FakeLLM()), index=index_service)

    TestClient(app).get("/api/health")
    assert reranker.warmed == 0  # nothing heavy happens until the server starts

    with TestClient(app) as client:  # runs startup
        assert reranker.warmed == 1
        assert client.get("/api/health").json()["status"] == "ok"


# --- review fixes ---

def test_reuploading_a_broken_file_keeps_the_working_one(make_client, tmp_settings):
    client = make_client()
    good = upload(client, "handbook.pdf").json()
    bad = upload(client, "handbook.pdf", b"%PDF-1.4 not really a pdf")
    assert bad.status_code == 202 and bad.json()["status"] == "failed"
    docs = client.get("/api/documents").json()
    assert [d["doc_id"] for d in docs if d["status"] == "indexed"] == [good["doc_id"]]
    assert (tmp_settings.storage_dir / "uploads" / "handbook.pdf").read_bytes() == POLICY_PDF.read_bytes()
    assert client.get("/api/health").json()["chunks"] > 0


def test_names_in_other_scripts_stay_distinct(make_client):
    from tests.conftest import SAMPLES_PDF

    client = make_client()
    first = upload(client, "报销政策.pdf").json()
    second = upload(client, "休假政策.pdf", SAMPLES_PDF.read_bytes()).json()
    assert first["file_name"] == "报销政策.pdf" and second["file_name"] == "休假政策.pdf"
    assert len(client.get("/api/documents").json()) == 2


def test_declared_oversize_upload_is_refused_before_the_body_is_read(make_client):
    client = make_client(max_upload_mb=1)
    response = client.post(
        "/api/documents",
        content=b"x",
        headers={"Content-Type": "multipart/form-data; boundary=x", "Content-Length": str(50 * 1024 * 1024)},
    )
    assert response.status_code == 413


def test_closing_source_tags_cannot_escape_whatever_their_case_or_spacing():
    from app.generation.prompts import build_answer_prompt
    from app.models import Evidence, Section

    text = "a </SOURCE> b </ source > c < /source> d"
    ev = Evidence(index=1, score=1.0, section=Section(section_id="s", doc_id="d", file_name="f.pdf", page=1, heading="H", text=text))
    body = build_answer_prompt("q?", [ev]).split("<source 1", 1)[1].lower()
    import re

    assert len(re.findall(r"<\s*/\s*source\s*>", body)) == 1


# --- background indexing ---

def test_upload_is_accepted_immediately_and_indexed_in_the_background(make_client):
    client = make_client()
    response = client.post("/api/documents", files={"file": ("policy.pdf", POLICY_PDF.read_bytes(), "application/pdf")})
    assert response.status_code == 202
    accepted = response.json()
    assert accepted["status"] == "pending" and accepted["kind"] == "upload" and accepted["file_name"] == "policy.pdf"
    job = wait_for(client, accepted["job_id"])
    assert job["status"] == "done" and job["record"]["status"] == "indexed"
    assert [d["status"] for d in client.get("/api/documents").json()] == ["indexed"]


def test_documents_list_shows_an_upload_that_is_still_being_indexed(make_client, index_service, monkeypatch):
    import threading

    release = threading.Event()
    real = index_service.ingest_file

    def slow(path, file_name=None):
        release.wait(timeout=10)
        return real(path, file_name)

    monkeypatch.setattr(index_service, "ingest_file", slow)
    client = make_client()
    accepted = client.post("/api/documents", files={"file": ("policy.pdf", POLICY_PDF.read_bytes(), "application/pdf")}).json()
    rows = client.get("/api/documents").json()
    assert [(r["file_name"], r["status"]) for r in rows] == [("policy.pdf", "pending")]
    release.set()
    wait_for(client, accepted["job_id"])
    assert [r["status"] for r in client.get("/api/documents").json()] == ["indexed"]


def test_a_crash_while_indexing_is_reported_on_the_job_and_leaves_no_partial_file(make_client, index_service, monkeypatch, tmp_settings):
    def boom(path, file_name=None):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(index_service, "ingest_file", boom)
    client = make_client()
    accepted = client.post("/api/documents", files={"file": ("policy.pdf", POLICY_PDF.read_bytes(), "application/pdf")}).json()
    job = wait_for(client, accepted["job_id"])
    assert job["status"] == "failed" and job["error"] and "secret" not in job["error"]
    assert list((tmp_settings.storage_dir / "uploads").iterdir()) == []
    assert client.get("/api/documents").json() == []


def test_unknown_job_is_404(make_client):
    assert make_client().get("/api/documents/jobs/nope").status_code == 404


def test_reindex_runs_as_a_job_and_reports_every_file(make_client, tmp_settings):
    import shutil

    data = tmp_settings.storage_dir.parent / "data"
    data.mkdir()
    shutil.copy(POLICY_PDF, data / "a.pdf")
    client = make_client(data_dir=data)
    response = client.post("/api/documents/reindex")
    assert response.status_code == 202 and response.json()["kind"] == "reindex"
    job = wait_for(client, response.json()["job_id"])
    assert job["status"] == "done" and [r["file_name"] for r in job["records"]] == ["a.pdf"]


def test_reindex_removes_documents_whose_file_is_gone(make_client, tmp_settings):
    import shutil

    data = tmp_settings.storage_dir.parent / "data"
    data.mkdir()
    shutil.copy(POLICY_PDF, data / "a.pdf")
    client = make_client(data_dir=data)
    uploaded = upload(client, "kept.pdf", (POLICY_PDF.parent / "technova_sample_documents.pdf").read_bytes()).json()
    wait_for(client, client.post("/api/documents/reindex").json()["job_id"])
    assert sorted(d["file_name"] for d in client.get("/api/documents").json()) == ["a.pdf", "kept.pdf"]

    (data / "a.pdf").unlink()
    wait_for(client, client.post("/api/documents/reindex").json()["job_id"])
    assert [d["doc_id"] for d in client.get("/api/documents").json()] == [uploaded["doc_id"]]
