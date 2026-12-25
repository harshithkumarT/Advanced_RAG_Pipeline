"""End-to-end answer quality, scored with Ragas using Gemini as the judge.

    python -m evals.run_ragas            # whole dataset
    python -m evals.run_ragas --limit 5  # quick look

Needs GEMINI_API_KEY. Exit codes: 0 all thresholds met, 1 below a threshold,
2 not configured.
"""

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from evals.retrieval_eval import HERE, THRESHOLDS, load_rows

RESULTS = HERE / "results"
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
GEMINI_OPENAI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/openai/"
CONCURRENCY = 4


def summarise(samples: list[dict]) -> dict:
    report: dict = {"samples": len(samples), "scored": {}}
    for metric in METRICS:
        values = [s["scores"][metric] for s in samples if s["scores"].get(metric) is not None]
        report[metric] = sum(values) / len(values) if values else None
        report["scored"][metric] = len(values)

    errored = [s for s in samples if "pipeline" in s.get("errors", {})]
    report["pipeline_errors"] = len(errored)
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


def build_judge(settings):
    """Ragas metrics judged by Gemini (through its OpenAI-compatible endpoint, which is
    the async client Ragas' structured-output adapter supports) and the pipeline's own
    embedding model."""
    from openai import AsyncOpenAI
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextRecall,
        Faithfulness,
    )

    client = AsyncOpenAI(api_key=settings.gemini_api_key, base_url=GEMINI_OPENAI_ENDPOINT)
    llm = llm_factory(settings.gemini_model, provider="openai", client=client)
    embeddings = HuggingFaceEmbeddings(model=settings.embedding_model, device="cpu")
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "context_precision": ContextPrecisionWithReference(llm=llm),
        "context_recall": ContextRecall(llm=llm),
    }


async def _score(judge: dict, sample: dict, gate: asyncio.Semaphore) -> None:
    """Fill sample['scores']; a metric that errors is recorded as None with the reason."""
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
            try:
                result = await call(judge[name])
                sample["scores"][name] = float(result.value)
            except Exception as exc:  # one bad judge call must not sink the run
                sample["scores"][name] = None
                sample.setdefault("errors", {})[name] = f"{type(exc).__name__}: {exc}"[:300]


def collect(pipeline, rows: list[dict]) -> list[dict]:
    """Run every question through the real pipeline."""
    from app.generation.llm import GenerationError

    samples = []
    for row in rows:
        sample = {
            "id": row["id"], "question": row["question"], "reference": row["reference"],
            "expected_answerable": row["answerable"], "answered": False, "response": "",
            "contexts": [], "claims": 0, "unsupported_claims": 0, "scores": {},
        }
        try:
            final = [e for e in pipeline.run(row["question"]) if e["type"] == "answer"][-1]
        except GenerationError as exc:
            sample["errors"] = {"pipeline": str(exc)}
            samples.append(sample)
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
    gate = asyncio.Semaphore(CONCURRENCY)
    scorable = [s for s in samples if s["expected_answerable"] and s["answered"] and s["contexts"]]
    await asyncio.gather(*(_score(judge, s, gate) for s in scorable))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    args = parser.parse_args(argv)

    from app.config import get_settings

    settings = get_settings()
    if not settings.gemini_api_key:
        print("GEMINI_API_KEY is not set. Add it to .env to run the Ragas evaluation.", file=sys.stderr)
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
    out.write_text(json.dumps({"model": settings.gemini_model, "report": report, "samples": samples}, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"Details: {out}")
    failures = below(report, json.loads(THRESHOLDS.read_text()))
    for failure in failures:
        print("BELOW THRESHOLD", failure, file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
