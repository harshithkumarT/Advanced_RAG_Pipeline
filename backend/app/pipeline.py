"""The whole path from a question to a verified answer, as a stream of stage events."""

import time
from collections.abc import Iterator

from app.config import Settings
from app.generation.answerer import generate_answer, rewrite_question
from app.generation.llm import LLM
from app.models import Answer, Evidence, SourceRef
from app.retrieval.retriever import Retriever


def _nearest(evidence: list[Evidence]) -> list[SourceRef]:
    return [
        SourceRef(
            number=e.index, file_name=e.section.file_name, page=e.section.page,
            heading=e.section.heading, passage=e.section.text,
        )
        for e in evidence
    ]


class Pipeline:
    def __init__(self, retriever: Retriever, llm: LLM):
        self.retriever = retriever
        self.llm = llm

    def run(self, question: str, history: list[dict] | None = None, filters: dict | None = None) -> Iterator[dict]:
        """Yields status events, then one answer event. Raises GenerationError if the model fails.

        The answer event also carries `evidence` (what the model was shown) for
        evaluation and logging; the API does not send it to browsers.
        """
        started = time.perf_counter()
        timings: dict[str, int] = {}

        def lap(name: str, since: float) -> None:
            timings[name] = round((time.perf_counter() - since) * 1000)

        query = question
        if history:
            yield {"type": "status", "stage": "rewriting"}
            t = time.perf_counter()
            query = rewrite_question(self.llm, question, history)
            lap("rewrite", t)

        yield {"type": "status", "stage": "retrieving", "query": query}
        t = time.perf_counter()
        result = self.retriever.retrieve(query, filters)
        lap("retrieve", t)

        if result.abstained:
            answer = Answer(answerable=False, nearest=_nearest(result.evidence))
        else:
            yield {"type": "status", "stage": "generating"}
            t = time.perf_counter()
            answer = generate_answer(self.llm, query, result.evidence)
            lap("generate", t)
            if not answer.answerable:
                answer.nearest = _nearest(result.evidence[:3])

        lap("total", started)
        yield {
            "type": "answer",
            "answer": answer.model_dump(),
            "query": query,
            "abstained": result.abstained,
            "top_score": result.top_score,
            "evidence": [e.model_dump() for e in result.evidence],
            "timings_ms": timings,
        }

    def answer(self, question: str, history: list[dict] | None = None, filters: dict | None = None) -> Answer:
        final = [event for event in self.run(question, history, filters) if event["type"] == "answer"][-1]
        return Answer(**final["answer"])


def build_pipeline(settings: Settings) -> tuple["Pipeline", "IndexService"]:  # noqa: F821
    """Wire the real components. Heavy imports happen here, not at module import."""
    from app.generation.llm import GeminiLLM
    from app.index.catalog import Catalog
    from app.index.service import IndexService
    from app.index.vector_store import VectorStore, make_embedder
    from app.retrieval.reranker import CrossEncoderReranker

    catalog = Catalog(settings.catalog_path)
    store = VectorStore(settings.chroma_dir, settings.collection_name, make_embedder(settings))
    index = IndexService(settings, catalog, store)
    retriever = Retriever(index, catalog, CrossEncoderReranker(settings.reranker_model), settings)
    return Pipeline(retriever, GeminiLLM(
        settings.gemini_api_key, settings.gemini_model,
        fallback_model=settings.gemini_fallback_model, timeout_s=settings.gemini_timeout_s,
    )), index
