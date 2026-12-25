"""Keyword search over the indexed chunks (BM25)."""

import re

from rank_bm25 import BM25Plus

from app.models import Chunk, ScoredChunk


def tokenize(text: str) -> list[str]:
    """Lowercase tokens that keep technical forms whole: '/api/leave-requests', 'node.js'."""
    raw = re.findall(r"[a-zA-Z0-9_./-]+", text.lower())
    tokens = [token.strip(".,!?;:()[]{}\"'") for token in raw]
    return [token for token in tokens if token]


def matches(chunk: Chunk, where: dict | None) -> bool:
    return not where or all(getattr(chunk, field, None) == value for field, value in where.items())


class BM25Index:
    """BM25+ rather than Okapi: Okapi's IDF is zero for a term found in exactly half
    the chunks and negative above that, which silently drops real matches in a small
    corpus. BM25+ keeps IDF positive, so a match is decided by shared terms instead."""

    def __init__(self, chunks: list[Chunk]):
        self._chunks = list(chunks)
        tokenized = [tokenize(c.text) for c in self._chunks]
        self._vocab = [set(tokens) for tokens in tokenized]
        # An empty corpus cannot be indexed (division by the corpus size).
        self._bm25 = BM25Plus(tokenized) if self._chunks else None

    def __len__(self) -> int:
        return len(self._chunks)

    def search(self, query: str, k: int, where: dict | None) -> list[ScoredChunk]:
        tokens = set(tokenize(query))
        if self._bm25 is None or not tokens:
            return []
        scores = self._bm25.get_scores(list(tokens))
        ranked = sorted(
            (
                i
                for i, chunk in enumerate(self._chunks)
                if tokens & self._vocab[i] and matches(chunk, where)
            ),
            key=lambda i: scores[i],
            reverse=True,
        )
        return [ScoredChunk(chunk=self._chunks[i], score=float(scores[i])) for i in ranked[:k]]
