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


def upload(client, name="policy.pdf", content=None):
    content = POLICY_PDF.read_bytes() if content is None else content
    return client.post("/api/documents", files={"file": (name, content, "application/pdf")})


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
    assert created.status_code == 201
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
    assert response.status_code == 201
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
