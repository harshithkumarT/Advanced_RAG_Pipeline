"""Question -> evidence: hybrid search, fusion, rerank, refusal gate, section expansion."""

from dataclasses import dataclass, field

from app.config import Settings
from app.index.catalog import Catalog
from app.index.service import IndexService
from app.models import Evidence, ScoredChunk
from app.retrieval.fusion import rrf
from app.retrieval.reranker import Reranker

NEAREST_WHEN_ABSTAINING = 3


@dataclass
class RetrievalResult:
    evidence: list[Evidence] = field(default_factory=list)
    abstained: bool = True
    top_score: float | None = None


class Retriever:
    def __init__(self, index: IndexService, catalog: Catalog, reranker: Reranker, settings: Settings):
        self.index = index
        self.catalog = catalog
        self.reranker = reranker
        self.settings = settings

    def warm(self) -> None:
        """Load both models and the keyword index, so the first question is not the slow one."""
        self.reranker.warm()
        self.index.vector_store.warm()
        self.index.bm25  # built on first access

    def retrieve(self, query: str, filters: dict | None = None) -> RetrievalResult:
        s = self.settings
        where = {k: v for k, v in (filters or {}).items() if v not in (None, "")} or None

        candidates = rrf(
            [
                self.index.vector_store.search(query, s.fetch_k, where),
                self.index.bm25.search(query, s.fetch_k, where),
            ]
        )[: s.fetch_k]
        if not candidates:
            return RetrievalResult()

        scores = self.reranker.score(query, [c.chunk.text for c in candidates])
        reranked = sorted(
            (ScoredChunk(chunk=c.chunk, score=score) for c, score in zip(candidates, scores)),
            key=lambda item: (-item.score, item.chunk.chunk_id),
        )
        top_score = reranked[0].score
        abstained = top_score < s.abstain_threshold

        limit = NEAREST_WHEN_ABSTAINING if abstained else None
        evidence = self._expand(reranked[: s.final_k], limit)
        # Nothing to show the model (e.g. the document was removed mid-search): refuse.
        return RetrievalResult(evidence=evidence, abstained=abstained or not evidence, top_score=top_score)

    def _expand(self, chunks: list[ScoredChunk], limit: int | None) -> list[Evidence]:
        """Replace each chunk by its whole section, best score first, within the budget."""
        best: dict[str, float] = {}
        for item in chunks:
            section_id = item.chunk.section_id
            best[section_id] = max(best.get(section_id, float("-inf")), item.score)

        evidence, used = [], 0
        for section_id, score in sorted(best.items(), key=lambda pair: (-pair[1], pair[0])):
            section = self.catalog.get_section(section_id)
            if section is None:
                continue  # document removed between search and expansion
            if evidence and used + len(section.text) > self.settings.context_char_budget:
                continue  # too big for what is left; a smaller section further down may still fit
            evidence.append(Evidence(index=len(evidence) + 1, section=section, score=score))
            used += len(section.text)
            if limit and len(evidence) >= limit:
                break
        return evidence
