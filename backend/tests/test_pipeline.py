import pytest

from app.generation.llm import GenerationError
from app.models import REFUSAL_TEXT, Answer
from app.pipeline import Pipeline
from app.retrieval.retriever import Retriever
from tests.conftest import SAMPLES_PDF, FakeLLM, FakeReranker


@pytest.fixture
def retriever(index_service, tmp_settings):
    index_service.ingest_file(SAMPLES_PDF)

    def build(fixed=None, threshold=-1.0):
        settings = tmp_settings.model_copy(update={"abstain_threshold": threshold})
        return Retriever(index_service, index_service.catalog, FakeReranker(fixed), settings)

    return build


def quoting_llm(prompt):
    """Restates the first two lines of source 1 and quotes them verbatim."""
    body = prompt.split("<source 1", 1)[1].split(">", 1)[1].split("</source>", 1)[0].strip()
    quote = "\n".join(body.split("\n")[:2])
    return {"answerable": True, "claims": [{"text": quote.replace("\n", " "), "citations": [{"source": 1, "quote": quote}]}]}


def stages(events):
    return [e["stage"] if e["type"] == "status" else e["type"] for e in events]


def test_events_without_history(retriever):
    events = list(Pipeline(retriever(), FakeLLM(quoting_llm)).run("How do I request leave?"))
    assert stages(events) == ["retrieving", "generating", "answer"]
    assert events[0]["query"] == "How do I request leave?"
    answer = Answer(**events[-1]["answer"])
    assert answer.answerable and answer.claims
    numbers = {s.number for s in answer.sources}
    assert all(c.source in numbers for claim in answer.claims for c in claim.citations)
    assert set(events[-1]["timings_ms"]) >= {"retrieve", "generate", "total"}


def test_events_with_history_rewrite_first(retriever):
    llm = FakeLLM("How do contractors request leave?", quoting_llm)
    history = [{"role": "user", "content": "How do I request leave?"}, {"role": "assistant", "content": "Via the API."}]
    events = list(Pipeline(retriever(), llm).run("And contractors?", history))
    assert stages(events) == ["rewriting", "retrieving", "generating", "answer"]
    assert events[1]["query"] == "How do contractors request leave?"


def test_abstaining_makes_no_model_call_and_returns_nearest_passages(retriever):
    llm = FakeLLM()
    events = list(Pipeline(retriever(fixed=-9.0, threshold=0.0), llm).run("Mars mining policy?"))
    assert stages(events) == ["retrieving", "answer"]
    answer = Answer(**events[-1]["answer"])
    assert answer.answerable is False and answer.claims == [] and answer.sources == []
    assert answer.nearest and [s.number for s in answer.nearest] == list(range(1, len(answer.nearest) + 1))
    assert llm.calls == []


def test_generation_error_propagates(retriever):
    with pytest.raises(GenerationError):
        list(Pipeline(retriever(), FakeLLM(GenerationError("down"))).run("How do I request leave?"))


def test_answer_helper_returns_the_final_answer(retriever):
    answer = Pipeline(retriever(), FakeLLM(quoting_llm)).answer("How do I request leave?")
    assert isinstance(answer, Answer) and answer.answerable


def test_refused_generation_still_offers_nearest_passages(retriever):
    answer = Pipeline(retriever(), FakeLLM({"answerable": False, "claims": []})).answer("How do I request leave?")
    assert answer.answerable is False and answer.nearest
