"""Data shapes shared by ingestion, retrieval, generation and the API."""

from typing import Literal

from pydantic import BaseModel, Field

REFUSAL_TEXT = "The documents don't cover this."


class Section(BaseModel):
    """Everything under one heading on one page. This is what the model reads."""

    section_id: str
    doc_id: str
    file_name: str
    page: int  # 1-based
    heading: str
    text: str


class Chunk(BaseModel):
    """A searchable slice of a section. This is what gets embedded and ranked."""

    chunk_id: str
    section_id: str
    doc_id: str
    file_name: str
    page: int
    heading: str
    text: str
    category: str = "General"
    document_id: str = "N/A"
    department: str = "N/A"
    version: str = "N/A"


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float


class Evidence(BaseModel):
    index: int  # 1-based source number shown to the model
    section: Section
    score: float


class Citation(BaseModel):
    source: int
    quote: str


class Claim(BaseModel):
    text: str
    citations: list[Citation]


class SourceRef(BaseModel):
    number: int
    file_name: str
    page: int
    heading: str
    passage: str
    quotes: list[str] = Field(default_factory=list)


class Answer(BaseModel):
    answerable: bool
    claims: list[Claim] = Field(default_factory=list)
    sources: list[SourceRef] = Field(default_factory=list)
    nearest: list[SourceRef] = Field(default_factory=list)
    unsupported_claims: int = 0  # sentences the model wrote that failed verification


class DocumentRecord(BaseModel):
    doc_id: str
    file_name: str
    sha256: str
    pages: int
    chunks: int
    status: Literal["pending", "indexed", "failed"]  # "pending" exists only in API listings
    error: str | None = None
    indexed_at: str
