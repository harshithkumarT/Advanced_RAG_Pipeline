from pathlib import Path

from app.config import Settings


def make(**env):
    return Settings(_env_file=None, **env)


def test_defaults_match_the_design():
    s = make()
    assert s.gemini_model == "gemini-3.8-flash"
    assert s.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert s.reranker_model == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert s.chroma_dir == Path("chroma_db")
    assert s.collection_name == "internal_documents"
    assert s.storage_dir == Path("storage")
    assert (s.chunk_size, s.chunk_overlap) == (500, 100)
    assert (s.fetch_k, s.final_k) == (20, 5)
    assert s.context_char_budget == 6000
    assert s.max_upload_mb == 25
    assert s.cors_origins == ["http://localhost:3000"]


def test_env_overrides_abstain_threshold(monkeypatch):
    monkeypatch.setenv("ABSTAIN_THRESHOLD", "1.5")
    assert make().abstain_threshold == 1.5


def test_refusal_copy_is_exact():
    from app.models import REFUSAL_TEXT

    assert REFUSAL_TEXT == "The documents don't cover this."
