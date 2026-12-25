import pytest

from app.models import Evidence, Section
from app.retrieval.retriever import RetrievalResult
from evals.retrieval_eval import below_thresholds, evaluate


def ev(index, heading, file="a.pdf"):
    section = Section(section_id=f"d:{index}", doc_id="d", file_name=file, page=1, heading=heading, text="t")
    return Evidence(index=index, section=section, score=1.0)


class StubRetriever:
    def __init__(self, results):
        self.results = results

    def retrieve(self, question, filters=None):
        return self.results[question]


def row(id, answerable, heading=None):
    expected = [{"file": "a.pdf", "heading": heading}] if heading else []
    return {"id": id, "question": id, "reference": "r" if answerable else None, "expected": expected, "answerable": answerable}


def test_metrics_on_hand_built_results():
    rows = [row("q1", True, "A"), row("q2", True, "B"), row("q3", True, "C"), row("q4", False)]
    retriever = StubRetriever(
        {
            "q1": RetrievalResult([ev(1, "A"), ev(2, "X")], abstained=False, top_score=5),  # hit at rank 1
            "q2": RetrievalResult([ev(1, "X"), ev(2, "B")], abstained=False, top_score=5),  # hit at rank 2
            "q3": RetrievalResult([ev(1, "X")], abstained=True, top_score=-3),  # miss, wrongly refused
            "q4": RetrievalResult([ev(1, "X")], abstained=True, top_score=-3),  # correctly refused
        }
    )
    report = evaluate(retriever, rows)
    assert report["hit_rate"] == pytest.approx(2 / 3)
    assert report["mrr"] == pytest.approx((1 + 0.5) / 3)
    assert report["refusal_accuracy"] == pytest.approx(3 / 4)
    assert {(m["id"], m["kind"]) for m in report["misses"]} == {("q3", "refused"), ("q3", "wrong_section")}


def test_same_heading_in_another_file_is_not_a_hit():
    retriever = StubRetriever({"q1": RetrievalResult([ev(1, "A", file="other.pdf")], abstained=False, top_score=1)})
    assert evaluate(retriever, [row("q1", True, "A")])["hit_rate"] == 0


def test_below_thresholds_names_only_failing_metrics():
    failures = below_thresholds({"hit_rate": 0.5, "mrr": 0.9}, {"hit_rate": 0.9, "mrr": 0.7}, ["hit_rate", "mrr"])
    assert len(failures) == 1 and failures[0].startswith("hit_rate")
