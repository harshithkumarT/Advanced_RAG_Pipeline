"""Reciprocal Rank Fusion: merge ranked lists without comparing their raw scores."""

from app.models import ScoredChunk


def rrf(result_lists: list[list[ScoredChunk]], k: int = 60) -> list[ScoredChunk]:
    fused: dict[str, ScoredChunk] = {}
    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            entry = fused.setdefault(item.chunk.chunk_id, ScoredChunk(chunk=item.chunk, score=0.0))
            entry.score += 1.0 / (k + rank)
    # Ties broken by id so the order is the same on every run.
    return sorted(fused.values(), key=lambda item: (-item.score, item.chunk.chunk_id))
