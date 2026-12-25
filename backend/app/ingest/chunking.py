"""Turn pages into sections (what the model reads) and chunks (what search ranks)."""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingest.headings import split_sections
from app.ingest.pdf import Page
from app.models import Chunk, Section

_DEFAULT_META = {"category": "General", "document_id": "N/A", "department": "N/A", "version": "N/A"}


def build_sections(doc_id: str, file_name: str, pages: list[Page]) -> list[Section]:
    sections = []
    for page in pages:
        for index, (heading, text) in enumerate(split_sections(page.text, page.emphasized)):
            sections.append(
                Section(
                    section_id=f"{doc_id}:{page.number}:{index}",
                    doc_id=doc_id,
                    file_name=file_name,
                    page=page.number,
                    heading=heading,
                    text=text,
                )
            )
    return sections


def _resolve_page_meta(page_meta: dict[int, dict[str, str]]) -> dict[int, dict[str, str]]:
    """A page without its own Document ID belongs to the document that started on an earlier page."""
    resolved, current = {}, None
    for page in sorted(page_meta):
        meta = page_meta[page]
        if meta.get("document_id", "N/A") != "N/A":
            current = meta
        resolved[page] = current if current is not None and meta.get("document_id", "N/A") == "N/A" else meta
    return resolved


def build_chunks(
    sections: list[Section],
    page_meta: dict[int, dict[str, str]],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    resolved = _resolve_page_meta(page_meta)
    chunks = []
    for section in sections:
        meta = resolved.get(section.page, _DEFAULT_META)
        for index, text in enumerate(splitter.split_text(section.text)):
            chunks.append(
                Chunk(
                    chunk_id=f"{section.section_id}:{index}",
                    section_id=section.section_id,
                    doc_id=section.doc_id,
                    file_name=section.file_name,
                    page=section.page,
                    heading=section.heading,
                    text=text,
                    **meta,
                )
            )
    return chunks
