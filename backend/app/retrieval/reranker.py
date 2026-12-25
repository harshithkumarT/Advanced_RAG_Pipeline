"""Cross-encoder relevance scoring of (question, passage) pairs."""

import threading
from typing import Protocol


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...

    def warm(self) -> None: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.model_name, device="cpu")
            return self._model

    def warm(self) -> None:
        """Load the model now instead of on the first question."""
        self._load()

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        scores = self._load().predict([(query, text) for text in texts])
        return [float(score) for score in scores]
