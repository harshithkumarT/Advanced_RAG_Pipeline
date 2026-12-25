import pytest

from evals.run_ragas import below, main, summarise


def sample(answerable_expected, answered, scores=None, claims=1, cited=1):
    return {
        "id": "x", "expected_answerable": answerable_expected, "answered": answered,
        "claims": claims, "cited_claims": cited, "scores": scores or {},
    }


def test_summary_averages_each_metric_over_the_samples_that_have_it():
    report = summarise(
        [
            sample(True, True, {"faithfulness": 1.0, "answer_relevancy": 0.8}),
            sample(True, True, {"faithfulness": 0.5, "answer_relevancy": None}),
            sample(False, False),
        ]
    )
    assert report["faithfulness"] == pytest.approx(0.75)
    assert report["answer_relevancy"] == pytest.approx(0.8)
    assert report["context_recall"] is None
    assert report["scored"] == {"faithfulness": 2, "answer_relevancy": 1, "context_precision": 0, "context_recall": 0}


def test_summary_counts_refusal_accuracy_and_citation_validity():
    report = summarise(
        [
            sample(True, True, claims=2, cited=2),
            sample(True, False, claims=0, cited=0),  # refused something answerable
            sample(False, False, claims=0, cited=0),
            sample(False, True, claims=1, cited=1),  # answered something unanswerable
        ]
    )
    assert report["answer_refusal_accuracy"] == pytest.approx(0.5)
    assert report["citation_validity"] == 1.0


def test_metric_that_was_never_scored_counts_as_below_threshold():
    failures = below({"faithfulness": None, "answer_relevancy": 0.95}, {"faithfulness": 0.9, "answer_relevancy": 0.8})
    assert failures == ["faithfulness: not scored (threshold 0.9)"]


def test_runner_exits_2_with_a_clear_message_when_no_key_is_set(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.chdir(tmp_path)  # no .env here
    from app.config import get_settings

    get_settings.cache_clear()
    assert main([]) == 2
    assert "GEMINI_API_KEY" in capsys.readouterr().err
    get_settings.cache_clear()
