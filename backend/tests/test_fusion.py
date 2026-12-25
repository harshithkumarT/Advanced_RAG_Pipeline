import pytest

from app.models import Chunk, ScoredChunk
from app.retrieval.fusion import rrf


def sc(name, score=1.0):
    chunk = Chunk(
        chunk_id=name, section_id="s", doc_id="d", file_name="a.pdf", page=1, heading="H", text=name,
        category="General", document_id="N/A", department="N/A", version="N/A",
    )
    return ScoredChunk(chunk=chunk, score=score)


def test_chunk_in_both_lists_wins_with_summed_reciprocal_ranks():
    fused = rrf([[sc("a"), sc("b")], [sc("b"), sc("c")]])
    assert [r.chunk.chunk_id for r in fused] == ["b", "a", "c"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].score == pytest.approx(1 / 61)


def test_empty_input_gives_empty_output():
    assert rrf([[], []]) == []
