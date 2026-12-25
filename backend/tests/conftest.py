import hashlib
import math
import re
from pathlib import Path

import pytest

from app.config import Settings

DATA = Path(__file__).resolve().parent.parent / "data"
POLICY_PDF = DATA / "TechNova_Company_Policy.pdf"
SAMPLES_PDF = DATA / "technova_sample_documents.pdf"


class FakeEmbedder:
    """Deterministic hashed bag-of-words vectors: shared words => similar vectors."""

    dims = 64

    def _embed(self, text):
        vec = [0.0] * self.dims
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            bucket = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dims
            vec[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


class FakeReranker:
    """Scores by word overlap unless fixed scores are given."""

    def __init__(self, fixed=None):
        self.fixed = fixed

    def warm(self):
        pass

    def score(self, query, texts):
        if self.fixed is not None:
            return [self.fixed] * len(texts) if isinstance(self.fixed, (int, float)) else list(self.fixed)[: len(texts)]
        q = set(re.findall(r"[a-z0-9]+", query.lower()))
        return [float(len(q & set(re.findall(r"[a-z0-9]+", t.lower())))) for t in texts]


class FakeLLM:
    """Returns queued values in order; an Exception instance is raised instead."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def _next(self, kind, prompt):
        self.calls.append((kind, prompt))
        if not self.responses:
            raise AssertionError(f"FakeLLM got an unexpected {kind} call")
        value = self.responses.pop(0)
        if isinstance(value, Exception):
            raise value
        if callable(value):
            return value(prompt)
        return value

    def generate_json(self, prompt, schema):
        return self._next("json", prompt)

    def generate_text(self, prompt):
        return self._next("text", prompt)


@pytest.fixture
def tmp_settings(tmp_path):
    return Settings(
        _env_file=None,
        chroma_dir=tmp_path / "chroma",
        storage_dir=tmp_path / "storage",
        gemini_api_key="",
    )


@pytest.fixture
def index_service(tmp_settings):
    from app.index.catalog import Catalog
    from app.index.service import IndexService
    from app.index.vector_store import VectorStore

    catalog = Catalog(tmp_settings.storage_dir / "catalog.json")
    store = VectorStore(tmp_settings.chroma_dir, tmp_settings.collection_name, FakeEmbedder())
    service = IndexService(tmp_settings, catalog, store)
    yield service
    store.close()
