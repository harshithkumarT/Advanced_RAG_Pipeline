"""Runtime settings, read from the environment and an optional .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_provider: Literal["gemini", "groq"] = "gemini"  # who writes the answers
    llm_timeout_s: int = 30  # per attempt; two attempts must fit inside the web proxy's 120 s

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    # Used for the second attempt when the main model fails or is overloaded. "" = retry the main model.
    gemini_fallback_model: str = "gemini-3.5-flash-lite"

    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_fallback_model: str = "openai/gpt-oss-20b"

    # Ragas judge. "" = same provider as the answers, and that provider's main model.
    judge_provider: Literal["", "gemini", "groq"] = ""
    judge_model: str = ""

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    chroma_dir: Path = Path("chroma_db")
    collection_name: str = "internal_documents"
    storage_dir: Path = Path("storage")  # catalog, uploads, feedback
    data_dir: Path = Path("data")  # documents shipped with the deployment

    chunk_size: int = 500
    chunk_overlap: int = 100

    fetch_k: int = 20  # candidates per search, and fused candidates sent to the reranker
    final_k: int = 5  # reranked chunks kept before expanding to sections
    context_char_budget: int = 6000
    # Cross-encoder logit of the best passage; below this the pipeline refuses without
    # calling the model. Measured on evals/dataset.jsonl with the models above
    # (2026-12-25): lowest answerable question scored 2.48, highest unanswerable -5.59.
    # -1.5 is the midpoint. Re-measure with `python -m evals.retrieval_eval` when the
    # corpus or either model changes.
    abstain_threshold: float = -1.5

    max_upload_mb: int = 25
    cors_origins: list[str] = ["http://localhost:3000"]

    def api_key_for(self, provider: str) -> str:
        return self.groq_api_key if provider == "groq" else self.gemini_api_key

    def model_for(self, provider: str) -> str:
        return self.groq_model if provider == "groq" else self.gemini_model

    @property
    def llm_api_key(self) -> str:
        return self.api_key_for(self.llm_provider)

    @property
    def llm_model(self) -> str:
        return self.model_for(self.llm_provider)

    @property
    def llm_fallback_model(self) -> str:
        return self.groq_fallback_model if self.llm_provider == "groq" else self.gemini_fallback_model

    @property
    def catalog_path(self) -> Path:
        return self.storage_dir / "catalog.json"

    @property
    def uploads_dir(self) -> Path:
        return self.storage_dir / "uploads"

    @property
    def feedback_path(self) -> Path:
        return self.storage_dir / "feedback.jsonl"


@lru_cache
def get_settings() -> Settings:
    return Settings()
