"""Retrieval quality without any language model: did the right section come back,
how high, and did the pipeline refuse when it should?

    python -m evals.retrieval_eval
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASET = HERE / "dataset.jsonl"
THRESHOLDS = HERE / "thresholds.json"


def load_rows(path: Path = DATASET) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def first_hit_rank(evidence, expected: list[dict]) -> int | None:
    wanted = {(item["file"], item["heading"]) for item in expected}
    for rank, item in enumerate(evidence, start=1):
        if (item.section.file_name, item.section.heading) in wanted:
            return rank
    return None


def evaluate(retriever, rows: list[dict]) -> dict:
    hits, reciprocal, correct_refusals, misses = 0, 0.0, 0, []
    answerable = [r for r in rows if r["answerable"]]
    for row in rows:
        result = retriever.retrieve(row["question"])
        if result.abstained != row["answerable"]:
            correct_refusals += 1
        else:
            misses.append({"id": row["id"], "kind": "refused" if row["answerable"] else "not_refused",
                           "top_score": result.top_score})
        if row["answerable"]:
            rank = first_hit_rank(result.evidence, row["expected"])
            if rank is None:
                misses.append({"id": row["id"], "kind": "wrong_section",
                               "got": [e.section.heading for e in result.evidence]})
            else:
                hits += 1
                reciprocal += 1.0 / rank
    return {
        "questions": len(rows),
        "hit_rate": hits / len(answerable) if answerable else 0.0,
        "mrr": reciprocal / len(answerable) if answerable else 0.0,
        "refusal_accuracy": correct_refusals / len(rows) if rows else 0.0,
        "misses": misses,
    }


def below_thresholds(report: dict, thresholds: dict, names: list[str]) -> list[str]:
    return [
        f"{name}: {report[name]:.3f} < {thresholds[name]}"
        for name in names
        if name in thresholds and report.get(name) is not None and report[name] < thresholds[name]
    ]


def main() -> int:
    from app.config import get_settings
    from app.pipeline import build_pipeline

    settings = get_settings()
    pipeline, index = build_pipeline(settings)
    index.reindex_all([settings.data_dir, settings.uploads_dir])
    report = evaluate(pipeline.retriever, load_rows())
    print(json.dumps(report, indent=2))
    report["retrieval_refusal_accuracy"] = report["refusal_accuracy"]
    failures = below_thresholds(
        report, json.loads(THRESHOLDS.read_text()), ["hit_rate", "mrr", "retrieval_refusal_accuracy"]
    )
    for failure in failures:
        print("BELOW THRESHOLD", failure, file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
