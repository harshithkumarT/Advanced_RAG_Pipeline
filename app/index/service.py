"""Keeps the catalog, the vector store and the keyword index in step with each other."""

import logging
import threading
from datetime import datetime, timezone
from pathlib import Path

from app.config import Settings
from app.index.bm25 import BM25Index
from app.index.catalog import Catalog
from app.index.vector_store import VectorStore
from app.ingest.chunking import build_chunks, build_sections
from app.ingest.pdf import extract_metadata, file_sha256, load_pages
from app.models import DocumentRecord

log = logging.getLogger(__name__)

NO_TEXT_ERROR = "No extractable text (scanned PDF?)"


class IndexService:
    def __init__(self, settings: Settings, catalog: Catalog, vector_store: VectorStore):
        self.settings = settings
        self.catalog = catalog
        self.vector_store = vector_store
        self._lock = threading.RLock()  # one writer at a time; readers take a consistent bm25
        self._bm25: BM25Index | None = None

    @property
    def bm25(self) -> BM25Index:
        with self._lock:
            if self._bm25 is None:
                self._bm25 = BM25Index(self.vector_store.all_chunks())
            return self._bm25

    def _rebuild_bm25(self) -> None:
        self._bm25 = BM25Index(self.vector_store.all_chunks())

    def ingest_file(self, path: Path, file_name: str | None = None) -> DocumentRecord:
        path = Path(path)
        file_name = file_name or path.name
        sha256 = file_sha256(path)
        doc_id = sha256[:16]

        with self._lock:
            existing = self.catalog.get_document(doc_id)
            if existing and existing.status == "indexed" and existing.file_name == file_name:
                return existing  # same bytes, already indexed

            # A different version under the same name, or the same bytes under an old
            # name, is replaced: one live version per document.
            for stale in (self.catalog.find_by_name(file_name), existing):
                if stale:
                    self._remove(stale.doc_id)

            record = self._index(path, file_name, sha256, doc_id)
            self._rebuild_bm25()
            return record

    def _index(self, path: Path, file_name: str, sha256: str, doc_id: str) -> DocumentRecord:
        def finish(status, pages=0, chunks=0, error=None, sections=()):
            record = DocumentRecord(
                doc_id=doc_id, file_name=file_name, sha256=sha256, pages=pages, chunks=chunks,
                status=status, error=error, indexed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )
            self.catalog.upsert_document(record, list(sections))
            return record

        try:
            pages = load_pages(path)
        except Exception as exc:  # pypdf raises many types for damaged files
            log.warning("could not read %s: %s", file_name, exc)
            return finish("failed", error=f"Could not read this PDF ({type(exc).__name__}).")

        if not any(page.text for page in pages):
            return finish("failed", pages=len(pages), error=NO_TEXT_ERROR)

        sections = build_sections(doc_id, file_name, pages)
        page_meta = {page.number: extract_metadata(page.text) for page in pages}
        chunks = build_chunks(sections, page_meta, self.settings.chunk_size, self.settings.chunk_overlap)
        try:
            self.vector_store.add(chunks)
        except Exception:
            self.vector_store.delete_document(doc_id)  # no half-indexed documents
            raise
        return finish("indexed", pages=len(pages), chunks=len(chunks), sections=sections)

    def _remove(self, doc_id: str) -> bool:
        self.vector_store.delete_document(doc_id)
        return self.catalog.delete_document(doc_id)

    def delete(self, doc_id: str) -> bool:
        with self._lock:
            if self.catalog.get_document(doc_id) is None:
                return False
            self._remove(doc_id)
            self._rebuild_bm25()
            return True

    def reindex_all(self, folders: list[Path]) -> list[DocumentRecord]:
        """Bring the index in line with the PDFs in `folders` (unchanged files are skipped)."""
        records = []
        for folder in folders:
            folder = Path(folder)
            if not folder.is_dir():
                continue
            for pdf in sorted(folder.glob("*.pdf")):
                records.append(self.ingest_file(pdf))
        return records
