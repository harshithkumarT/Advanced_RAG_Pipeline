"""Retrieval quality with the real embedding and reranking models.

Run with:  pytest -m models
"""

import json

import pytest

from evals.retrieval_eval import THRESHOLDS, evaluate, load_rows
from tests.conftest import POLICY_PDF, SAMPLES_PDF

pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def retriever(tmp_path_factory):
    from app.config import Settings
    from app.index.catalog import Catalog
    from app.index.service import IndexService
    from app.index.vector_store import VectorStore, make_embedder
    from app.retrieval.reranker import CrossEncoderReranker
    from app.retrieval.retriever import Retriever

    root = tmp_path_factory.mktemp("quality")
    # Deployment defaults, not whatever .env or the shell happens to hold.
    settings = Settings(_env_file=None, chroma_dir=root / "chroma", storage_dir=root / "storage")
    catalog = Catalog(settings.catalog_path)
    index = IndexService(settings, catalog, VectorStore(settings.chroma_dir, settings.collection_name, make_embedder(settings)))
    index.ingest_file(POLICY_PDF)
    index.ingest_file(SAMPLES_PDF)
    return Retriever(index, catalog, CrossEncoderReranker(settings.reranker_model), settings)


def test_leave_endpoint_question_finds_the_leave_request_api_section(retriever):
    result = retriever.retrieve("What is the API endpoint for submitting leave requests?")
    assert result.abstained is False
    assert result.evidence[0].section.heading == "Leave Request API"


def test_question_far_outside_the_documents_is_refused(retriever):
    assert retriever.retrieve("What is the company's policy on cryptocurrency mining on Mars?").abstained is True


def test_eval_set_meets_the_retrieval_thresholds(retriever):
    report = evaluate(retriever, load_rows())
    thresholds = json.loads(THRESHOLDS.read_text())
    assert report["hit_rate"] >= thresholds["hit_rate"], report["misses"]
    assert report["mrr"] >= thresholds["mrr"], report["misses"]
    assert report["refusal_accuracy"] >= thresholds["retrieval_refusal_accuracy"], report["misses"]
