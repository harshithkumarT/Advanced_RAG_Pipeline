import pytest

from app.retrieval.retriever import Retriever
from tests.conftest import POLICY_PDF, SAMPLES_PDF, FakeReranker


def make(index_service, settings, reranker=None, **overrides):
    settings = settings.model_copy(update=overrides)
    return Retriever(index_service, index_service.catalog, reranker or FakeReranker(), settings)


def test_empty_index_abstains_without_raising(index_service, tmp_settings):
    result = make(index_service, tmp_settings).retrieve("What is the leave policy?")
    assert result.abstained is True and result.evidence == [] and result.top_score is None


def test_top_score_below_threshold_abstains_and_keeps_at_most_three_nearest(index_service, tmp_settings):
    index_service.ingest_file(SAMPLES_PDF)
    result = make(index_service, tmp_settings, FakeReranker(fixed=-5.0), abstain_threshold=0.0).retrieve("annual leave")
    assert result.abstained is True and result.top_score == -5.0
    assert 1 <= len(result.evidence) <= 3


def test_score_at_or_above_threshold_answers(index_service, tmp_settings):
    index_service.ingest_file(SAMPLES_PDF)
    result = make(index_service, tmp_settings, FakeReranker(fixed=2.0), abstain_threshold=2.0).retrieve("annual leave")
    assert result.abstained is False and result.evidence


def test_evidence_is_numbered_from_one_with_one_entry_per_section(index_service, tmp_settings):
    index_service.ingest_file(SAMPLES_PDF)
    result = make(index_service, tmp_settings, abstain_threshold=-1.0).retrieve("leave request approval payroll")
    assert [e.index for e in result.evidence] == list(range(1, len(result.evidence) + 1))
    ids = [e.section.section_id for e in result.evidence]
    assert len(ids) == len(set(ids))
    scores = [e.score for e in result.evidence]
    assert scores == sorted(scores, reverse=True)


def test_filters_apply_to_both_searches(index_service, tmp_settings):
    policy = index_service.ingest_file(POLICY_PDF)
    index_service.ingest_file(SAMPLES_PDF)
    result = make(index_service, tmp_settings, abstain_threshold=-1.0).retrieve("leave", {"doc_id": policy.doc_id})
    assert result.evidence and {e.section.doc_id for e in result.evidence} == {policy.doc_id}


def test_tiny_budget_still_returns_one_section(index_service, tmp_settings):
    index_service.ingest_file(SAMPLES_PDF)
    result = make(index_service, tmp_settings, abstain_threshold=-1.0, context_char_budget=1).retrieve("leave")
    assert len(result.evidence) == 1


def test_blank_filter_values_are_ignored(index_service, tmp_settings):
    index_service.ingest_file(SAMPLES_PDF)
    result = make(index_service, tmp_settings, abstain_threshold=-1.0).retrieve("leave", {"category": None, "doc_id": ""})
    assert result.evidence


def test_warm_loads_reranker_and_embedder_once_each(index_service, tmp_settings):
    calls = []

    class Recording(FakeReranker):
        def warm(self):
            calls.append("reranker")

    original = index_service.vector_store.warm
    index_service.vector_store.warm = lambda: (calls.append("embedder"), original())
    make(index_service, tmp_settings, Recording()).warm()
    assert sorted(calls) == ["embedder", "reranker"]


def test_no_usable_section_means_abstain_instead_of_asking_the_model_with_no_sources(index_service, tmp_settings, monkeypatch):
    index_service.ingest_file(SAMPLES_PDF)
    monkeypatch.setattr(index_service.catalog, "get_section", lambda section_id: None)
    result = make(index_service, tmp_settings, abstain_threshold=-1.0).retrieve("leave")
    assert result.evidence == [] and result.abstained is True


def test_a_section_too_big_for_the_budget_does_not_hide_smaller_ones_after_it(index_service, tmp_settings):
    index_service.ingest_file(SAMPLES_PDF)
    full = make(index_service, tmp_settings, abstain_threshold=-1.0).retrieve("leave request approval payroll")
    sizes = [len(e.section.text) for e in full.evidence]
    assert len(sizes) >= 3
    # room for the first section and the smallest later one, but not the one in between
    later = sizes[1:]
    if min(later) == later[0]:
        pytest.skip("second section is already the smallest; ordering gives nothing to skip")
    budget = sizes[0] + min(later)
    tight = make(index_service, tmp_settings, abstain_threshold=-1.0, context_char_budget=budget).retrieve(
        "leave request approval payroll"
    )
    assert len(tight.evidence) >= 2
