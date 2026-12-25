"""End-to-end answer quality, scored with Ragas using a language model as the judge.

    python -m evals.run_ragas            # whole dataset
    python -m evals.run_ragas --limit 5  # quick look

Needs the API key of the configured provider (GEMINI_API_KEY or GROQ_API_KEY). Exit codes: 0 all thresholds met, 1 below a threshold,
2 not configured, 3 stopped early because the key's request quota ran out.
"""

import argparse
import asyncio
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from evals.retrieval_eval import HERE, THRESHOLDS, load_rows

RESULTS = HERE / "results"
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
GEMINI_OPENAI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/openai/"
_DAILY = ("perday", "per day", "(rpd)", "(tpd)")  # how Gemini and Groq name a per-day limit in a 429
CONCURRENCY = 2  # judge calls in flight; low on purpose, free-tier keys are rate limited
MAX_ATTEMPTS = 7
BASE_DELAY_S = 5.0
MAX_WAIT_S = 120.0  # an API "retry in" longer than this is an exhausted quota, not a busy minute
_TRANSIENT = ("429", "resource_exhausted", "ratelimit", "rate limit", "503", "504", "unavailable",
              "deadline", "timed out", "timeout", "busy")


class QuotaExhausted(Exception):
    """The key's request allowance for a model is used up; waiting a few minutes will not help."""


def error_detail(exc: BaseException) -> str:
    """Everything the error and the errors it wraps have to say. The wrapper Ragas raises
    reads only "Error code: 429"; the quota that was hit is in the response body of the
    error underneath it."""
    parts: list[str] = []
    seen: set[int] = set()
    todo: list = [exc]
    while todo and len(seen) < 25:
        current = todo.pop()
        if not isinstance(current, BaseException) or id(current) in seen:
            continue
        seen.add(id(current))
        parts.append(f"{type(current).__name__} {current}")
        if getattr(current, "body", None):
            parts.append(str(current.body))
        todo += [current.__cause__, current.__context__]
        todo += [getattr(attempt, "exception", None) for attempt in getattr(current, "failed_attempts", None) or []]
    return " ".join(parts)


def is_transient(exc: BaseException) -> bool:
    """Rate limits, overload and timeouts: worth waiting for. Anything else is a real failure."""
    text = error_detail(exc).lower()
    return any(marker in text for marker in _TRANSIENT)


def retry_hint_s(exc: BaseException) -> float | None:
    """How long the API says to wait, from `"retryDelay": "32s"` or "Please retry in 4h45m23.9s"
    (Gemini) or "Please try again in 7m12s" (Groq)."""
    text = error_detail(exc)
    if found := re.search(r"retryDelay\W+(\d+(?:\.\d+)?)s", text):
        return float(found.group(1))
    if found := re.search(r"(?:retry|try again) in (?:(\d+)h)?(?:(\d+)m(?!s))?(\d+(?:\.\d+)?)s", text):
        hours, minutes, seconds = found.groups()
        return int(hours or 0) * 3600 + int(minutes or 0) * 60 + float(seconds)
    return None


def _duration(seconds: float) -> str:
    hours, minutes = int(seconds // 3600), int(seconds % 3600 // 60)
    return f"{hours} h {minutes} min" if hours else f"{max(minutes, 1)} min"


def next_wait(exc: BaseException, attempt: int, base_delay: float = BASE_DELAY_S) -> float | None:
    """Seconds to wait before trying again after failed attempt number `attempt`, or None
    when the error is not worth retrying. Raises QuotaExhausted for a per-day limit, or
    when the API asks for a longer wait than a run should sit through."""
    if not is_transient(exc):
        return None
    hint = retry_hint_s(exc)
    detail = error_detail(exc).lower()
    if any(marker in detail for marker in _DAILY) or (hint is not None and hint > MAX_WAIT_S):
        resets = f"; it resets in about {_duration(hint)}" if hint else ""
        raise QuotaExhausted(f"the API key's request quota for this model is used up{resets}") from exc
    return max(base_delay * 2 ** (attempt - 1), hint or 0.0)


async def call_with_backoff(call, sleep=asyncio.sleep, base_delay: float = BASE_DELAY_S, max_attempts: int = MAX_ATTEMPTS):
    """Await `call()`; on a transient error wait base_delay, 2x, 4x, ... (or as long as
    the API asks, if longer) and try again. An exhausted quota raises QuotaExhausted at once."""
    for attempt in range(1, max_attempts + 1):
        try:
            return await call()
        except Exception as exc:
            wait = next_wait(exc, attempt, base_delay)
            if wait is None or attempt == max_attempts:
                raise
            await sleep(wait)


def summarise(samples: list[dict]) -> dict:
    report: dict = {"samples": len(samples), "scored": {}}
    for metric in METRICS:
        values = [s["scores"][metric] for s in samples if s["scores"].get(metric) is not None]
        report[metric] = sum(values) / len(values) if values else None
        report["scored"][metric] = len(values)

    errored = [s for s in samples if "pipeline" in s.get("errors", {})]
    report["pipeline_errors"] = len(errored)
    # True when the run was cut short by the key's quota: the scores above are then partial.
    report["quota_exhausted"] = any(s.get("quota_exhausted") for s in samples)
    correct = sum(
        1 for s in samples if s["answered"] == s["expected_answerable"] and "pipeline" not in s.get("errors", {})
    )
    report["answer_refusal_accuracy"] = correct / len(samples) if samples else None
    # Of the sentences the model wrote, how many survived the citation check.
    kept = sum(s["claims"] for s in samples)
    written = kept + sum(s.get("unsupported_claims", 0) for s in samples)
    report["citation_validity"] = kept / written if written else 1.0
    return report


def below(report: dict, thresholds: dict) -> list[str]:
    failures = []
    for name, minimum in thresholds.items():
        if name not in report:
            continue
        value = report[name]
        if value is None:
            failures.append(f"{name}: not scored (threshold {minimum})")
        elif value < minimum:
            failures.append(f"{name}: {value:.3f} < {minimum}")
    return failures


def judge_target(settings) -> dict:
    """Which provider and model score the answers, and how to reach them. Both providers
    are reached through their OpenAI-compatible endpoint, which is the async client
    Ragas' structured-output adapter supports."""
    from app.generation.llm import GROQ_BASE_URL

    provider = settings.judge_provider or settings.llm_provider
    return {
        "provider": provider,
        "model": settings.judge_model or settings.model_for(provider),
        "api_key": settings.api_key_for(provider),
        "base_url": GROQ_BASE_URL if provider == "groq" else GEMINI_OPENAI_ENDPOINT,
    }


def build_judge(settings):
    """Ragas metrics scored by the judge model, with the pipeline's own embedding model."""
    from openai import AsyncOpenAI
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextRecall,
        Faithfulness,
    )

    target = judge_target(settings)
    client = AsyncOpenAI(api_key=target["api_key"], base_url=target["base_url"])
    llm = llm_factory(target["model"], provider="openai", client=client)
    embeddings = HuggingFaceEmbeddings(model=settings.embedding_model, device="cpu")
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "context_precision": ContextPrecisionWithReference(llm=llm),
        "context_recall": ContextRecall(llm=llm),
    }


async def _score(judge: dict, sample: dict, gate: asyncio.Semaphore, stop: asyncio.Event) -> None:
    """Fill sample['scores']; a metric that errors is recorded as None with the reason.
    `stop` is set by the first call that finds the judge's quota used up; every call
    after that is skipped instead of being sent to fail the same way."""
    question, response = sample["question"], sample["response"]
    contexts, reference = sample["contexts"], sample["reference"]
    calls = {
        "faithfulness": lambda m: m.ascore(user_input=question, response=response, retrieved_contexts=contexts),
        "answer_relevancy": lambda m: m.ascore(user_input=question, response=response),
        "context_precision": lambda m: m.ascore(user_input=question, reference=reference, retrieved_contexts=contexts),
        "context_recall": lambda m: m.ascore(user_input=question, retrieved_contexts=contexts, reference=reference),
    }
    for name, call in calls.items():
        async with gate:
            if stop.is_set():
                sample["scores"][name] = None
                sample["quota_exhausted"] = True
                sample.setdefault("errors", {})[name] = "skipped: judge quota used up"
                continue
            try:
                result = await call_with_backoff(lambda: call(judge[name]))
                sample["scores"][name] = float(result.value)
            except QuotaExhausted as exc:
                stop.set()
                sample["scores"][name] = None
                sample["quota_exhausted"] = True
                sample.setdefault("errors", {})[name] = f"QuotaExhausted: {exc}"
            except Exception as exc:  # one bad judge call must not sink the run
                sample["scores"][name] = None
                sample.setdefault("errors", {})[name] = f"{type(exc).__name__}: {exc}"[:300]


def collect(pipeline, rows: list[dict], sleep=time.sleep) -> list[dict]:
    """Run every question through the real pipeline. Stops early, with the failing
    question as the last sample, when the answer model's quota is used up."""
    from app.generation.llm import GenerationError

    samples = []
    for row in rows:
        sample = {
            "id": row["id"], "question": row["question"], "reference": row["reference"],
            "expected_answerable": row["answerable"], "answered": False, "response": "",
            "contexts": [], "claims": 0, "unsupported_claims": 0, "scores": {},
        }
        final, problem = None, None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                final = [e for e in pipeline.run(row["question"]) if e["type"] == "answer"][-1]
                break
            except GenerationError as exc:
                problem = exc
                try:
                    wait = next_wait(exc, attempt)
                except QuotaExhausted as quota:
                    problem = quota
                    sample["quota_exhausted"] = True
                    break
                if wait is None or attempt == MAX_ATTEMPTS:
                    break
                sleep(wait)
        if final is None:
            sample["errors"] = {"pipeline": str(problem)}
            samples.append(sample)
            if sample.get("quota_exhausted"):
                break
            continue
        answer = final["answer"]
        sample["answered"] = answer["answerable"]
        sample["response"] = " ".join(claim["text"] for claim in answer["claims"])
        sample["contexts"] = [item["section"]["text"] for item in final["evidence"]]
        sample["claims"] = len(answer["claims"])
        sample["unsupported_claims"] = answer.get("unsupported_claims", 0)
        samples.append(sample)
    return samples


async def score_all(judge: dict, samples: list[dict]) -> None:
    gate, stop = asyncio.Semaphore(CONCURRENCY), asyncio.Event()
    scorable = [s for s in samples if s["expected_answerable"] and s["answered"] and s["contexts"]]
    await asyncio.gather(*(_score(judge, s, gate, stop) for s in scorable))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    args = parser.parse_args(argv)

    from app.config import get_settings

    settings = get_settings()
    judge = judge_target(settings)
    missing = sorted({f"{p.upper()}_API_KEY" for p, key in ((settings.llm_provider, settings.llm_api_key), (judge["provider"], judge["api_key"])) if not key})
    if missing:
        print(f"{' and '.join(missing)} is not set. Add it to .env to run the Ragas evaluation.", file=sys.stderr)
        return 2

    from app.pipeline import build_pipeline

    rows = load_rows()[: args.limit] if args.limit else load_rows()
    pipeline, index = build_pipeline(settings)
    index.reindex_all([settings.data_dir, settings.uploads_dir])

    samples = collect(pipeline, rows)
    asyncio.run(score_all(build_judge(settings), samples))
    report = summarise(samples)

    RESULTS.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = RESULTS / f"{stamp}.json"
    out.write_text(json.dumps({"model": f"{settings.llm_provider}/{settings.llm_model}", "judge": f"{judge['provider']}/{judge['model']}", "report": report, "samples": samples}, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"Details: {out}")
    if report["quota_exhausted"]:
        print(
            f"INCOMPLETE: the API key's request quota ran out after {len(samples)} of {len(rows)} questions, "
            "so the scores above are partial and were not checked against the thresholds. "
            "Run again when the quota resets, or use a key with a higher limit.",
            file=sys.stderr,
        )
        return 3
    failures = below(report, json.loads(THRESHOLDS.read_text()))
    for failure in failures:
        print("BELOW THRESHOLD", failure, file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
