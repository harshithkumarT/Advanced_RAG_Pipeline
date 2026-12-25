import pytest

from evals.run_ragas import below, main, summarise


def sample(answerable_expected, answered, scores=None, claims=1, cited=1):
    return {
        "id": "x", "expected_answerable": answerable_expected, "answered": answered,
        "claims": claims, "scores": scores or {},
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


def test_citation_validity_is_the_share_of_model_claims_that_survived_checking():
    kept = sample(True, True, claims=3, cited=3)
    kept["unsupported_claims"] = 1
    assert summarise([kept])["citation_validity"] == pytest.approx(3 / 4)


def test_a_pipeline_error_is_not_counted_as_a_correct_refusal():
    failed = sample(False, False, claims=0, cited=0)
    failed["errors"] = {"pipeline": "boom"}
    report = summarise([failed, sample(False, False, claims=0, cited=0)])
    assert report["answer_refusal_accuracy"] == pytest.approx(0.5)
    assert report["pipeline_errors"] == 1


# --- found with a real key: free-tier rate limits fail most judge calls ---

import asyncio  # noqa: E402

from evals.run_ragas import call_with_backoff, is_transient  # noqa: E402


class RateLimitError(Exception):
    pass


def test_rate_limited_call_is_retried_with_growing_waits():
    waits, attempts = [], []

    async def sleep(seconds):
        waits.append(seconds)

    async def call():
        attempts.append(1)
        if len(attempts) < 4:
            raise RateLimitError("429 RESOURCE_EXHAUSTED")
        return "scored"

    assert asyncio.run(call_with_backoff(call, sleep=sleep, base_delay=2, max_attempts=6)) == "scored"
    assert waits == [2, 4, 8]


def test_gives_up_after_max_attempts_and_raises_the_last_error():
    async def sleep(_):
        pass

    async def call():
        raise RateLimitError("429")

    with pytest.raises(RateLimitError):
        asyncio.run(call_with_backoff(call, sleep=sleep, max_attempts=3))


def test_errors_that_are_not_transient_are_not_retried():
    calls = []

    async def call():
        calls.append(1)
        raise ValueError("bad schema")

    with pytest.raises(ValueError):
        asyncio.run(call_with_backoff(call, sleep=None, max_attempts=5))
    assert len(calls) == 1


@pytest.mark.parametrize("text", ["429 RESOURCE_EXHAUSTED", "503 UNAVAILABLE", "The language model is busy right now.", "Request timed out"])
def test_transient_errors_are_recognised(text):
    assert is_transient(RuntimeError(text))
    assert not is_transient(RuntimeError("invalid api key"))


# --- found with a real key: the 429s were the free tier's *daily* request cap, which no wait fixes ---

from evals.run_ragas import QuotaExhausted, _score, collect, retry_hint_s  # noqa: E402

DAILY_BODY = {
    "error": {
        "code": 429,
        "message": "You exceeded your current quota. Please retry in 4h45m23.9s.",
        "status": "RESOURCE_EXHAUSTED",
        "details": [
            {"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier", "quotaValue": "20"}]},
            {"retryDelay": "17123s"},
        ],
    }
}
MINUTE_BODY = {
    "error": {
        "code": 429,
        "status": "RESOURCE_EXHAUSTED",
        "details": [
            {"violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]},
            {"retryDelay": "32s"},
        ],
    }
}


class InstructorRetryException(Exception):
    """Stand-in for the wrapper Ragas raises: its own text is only 'Error code: 429'."""


def wrapped(body) -> Exception:
    inner = RateLimitError("Error code: 429")
    inner.body = body
    outer = InstructorRetryException("Error code: 429")
    outer.__cause__ = inner
    return outer


def test_daily_quota_is_not_retried_and_says_when_it_resets():
    waits, calls = [], []

    async def sleep(seconds):
        waits.append(seconds)

    async def call():
        calls.append(1)
        raise wrapped(DAILY_BODY)

    with pytest.raises(QuotaExhausted, match="4 h 45 min"):
        asyncio.run(call_with_backoff(call, sleep=sleep))
    assert (len(calls), waits) == (1, [])


def test_per_minute_limit_waits_as_long_as_the_server_asks():
    waits, calls = [], []

    async def sleep(seconds):
        waits.append(seconds)

    async def call():
        calls.append(1)
        if len(calls) == 1:
            raise wrapped(MINUTE_BODY)
        return "scored"

    assert asyncio.run(call_with_backoff(call, sleep=sleep, base_delay=5)) == "scored"
    assert waits == [32]


def test_retry_hint_is_read_from_either_form_the_api_uses():
    assert retry_hint_s(wrapped(DAILY_BODY)) == pytest.approx(17123)
    assert retry_hint_s(RuntimeError("429. Please retry in 1h2m3.5s.")) == pytest.approx(3723.5)
    assert retry_hint_s(RuntimeError("503 UNAVAILABLE")) is None


class QuotaMetric:
    def __init__(self):
        self.calls = 0

    async def ascore(self, **_):
        self.calls += 1
        raise wrapped(DAILY_BODY)


def scorable(sample_id):
    return {"id": sample_id, "question": "q", "response": "r", "contexts": ["c"], "reference": "ref",
            "expected_answerable": True, "answered": True, "claims": 1, "scores": {}}


def test_once_the_judge_quota_is_gone_the_remaining_judge_calls_are_skipped():
    metric = QuotaMetric()
    judge = {name: metric for name in ("faithfulness", "answer_relevancy", "context_precision", "context_recall")}
    samples = [scorable("a"), scorable("b"), scorable("c")]

    async def run():
        gate, stop = asyncio.Semaphore(1), asyncio.Event()
        await asyncio.gather(*(_score(judge, s, gate, stop) for s in samples))

    asyncio.run(run())
    assert metric.calls == 1
    assert all(s["scores"] == dict.fromkeys(judge) for s in samples)
    report = summarise(samples)
    assert report["quota_exhausted"] is True


def test_report_without_quota_trouble_says_so():
    assert summarise([sample(True, True, {"faithfulness": 1.0})])["quota_exhausted"] is False


def test_collect_stops_at_the_first_question_the_answer_model_has_no_quota_for():
    from app.generation.llm import GenerationError

    asked, slept = [], []

    class Pipeline:
        def run(self, question):
            asked.append(question)
            try:
                raise RuntimeError(f"429 RESOURCE_EXHAUSTED. {DAILY_BODY}")
            except RuntimeError as exc:
                raise GenerationError("The language model is busy right now. Please try again in a moment.") from exc

    rows = [{"id": str(i), "question": f"q{i}", "reference": "", "answerable": True} for i in range(3)]
    samples = collect(Pipeline(), rows, sleep=slept.append)
    assert (asked, slept) == (["q0"], [])
    assert len(samples) == 1 and "pipeline" in samples[0]["errors"]
    assert summarise(samples)["quota_exhausted"] is True


# --- Groq as judge and as answer model ---

from app.config import Settings  # noqa: E402
from evals.run_ragas import judge_target, next_wait  # noqa: E402

GROQ_DAILY = ("Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-120b` in organization "
              "`org_x` service tier `on_demand` on requests per day (RPD): Limit 100, Used 100, Requested 1. "
              "Please try again in 14m24s.', 'type': 'requests', 'code': 'rate_limit_exceeded'}}")
GROQ_MINUTE = ("Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-120b` on tokens per "
               "minute (TPM): Limit 8000, Used 7900, Requested 600. Please try again in 7.66s.', 'code': 'rate_limit_exceeded'}}")


def test_groq_daily_limit_stops_the_run_and_groq_minute_limit_is_waited_out():
    with pytest.raises(QuotaExhausted, match="14 min"):
        next_wait(RateLimitError(GROQ_DAILY), 1)
    assert next_wait(RateLimitError(GROQ_MINUTE), 1, base_delay=2) == pytest.approx(7.66)  # as long as the API asks
    assert next_wait(RateLimitError(GROQ_MINUTE), 1, base_delay=20) == 20  # but never less than the base delay


def test_judge_defaults_to_the_answer_provider_and_can_be_a_different_one():
    same = judge_target(Settings(_env_file=None, llm_provider="groq", groq_api_key="gk"))
    assert (same["provider"], same["model"], same["api_key"]) == ("groq", "openai/gpt-oss-120b", "gk")
    assert same["base_url"] == "https://api.groq.com/openai/v1"

    split = judge_target(Settings(_env_file=None, gemini_api_key="mk", groq_api_key="gk",
                                  judge_provider="groq", judge_model="llama-3.3-70b-versatile"))
    assert (split["provider"], split["model"], split["api_key"]) == ("groq", "llama-3.3-70b-versatile", "gk")

    gemini = judge_target(Settings(_env_file=None, gemini_api_key="mk"))
    assert (gemini["provider"], gemini["model"]) == ("gemini", "gemini-3.8-flash")
    assert "generativelanguage.googleapis.com" in gemini["base_url"]


def test_runner_names_the_groq_key_when_groq_is_selected_without_one(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "present")
    monkeypatch.chdir(tmp_path)
    from app.config import get_settings

    get_settings.cache_clear()
    assert main([]) == 2
    assert "GROQ_API_KEY" in capsys.readouterr().err
    get_settings.cache_clear()
