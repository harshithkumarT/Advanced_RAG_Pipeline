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
        # Writers (ingest, delete) take turns. Searches never wait for them: they read
        # whichever keyword index was last published.
        self._write_lock = threading.RLock()
        self._bm25_init = threading.Lock()
        self._bm25: BM25Index | None = None

    @property
    def bm25(self) -> BM25Index:
        current = self._bm25
        if current is None:
            with self._bm25_init:
                if self._bm25 is None:
                    self._bm25 = BM25Index(self.vector_store.all_chunks())
                current = self._bm25
        return current

    def _rebuild_bm25(self) -> None:
        self._bm25 = BM25Index(self.vector_store.all_chunks())

    def _record(self, doc_id, file_name, sha256, status, pages=0, chunks=0, error=None) -> DocumentRecord:
        return DocumentRecord(
            doc_id=doc_id, file_name=file_name, sha256=sha256, pages=pages, chunks=chunks, status=status,
            error=error, indexed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )

    def ingest_file(self, path: Path, file_name: str | None = None) -> DocumentRecord:
        """Index one PDF. A file that cannot be indexed never displaces a working
        document of the same name: the failure is returned and the old version stays."""
        path = Path(path)
        file_name = file_name or path.name
        sha256 = file_sha256(path)
        doc_id = sha256[:16]

        with self._write_lock:
            existing = self.catalog.get_document(doc_id)
            if (
                existing
                and existing.status == "indexed"
                and existing.file_name == file_name
                and self.vector_store.count_document(doc_id) == existing.chunks
            ):
                return existing  # same bytes, fully indexed

            # Read and chunk the new file before touching anything that works today.
            failure = None
            try:
                pages = load_pages(path)
            except Exception as exc:  # pypdf raises many types for damaged files
                log.warning("could not read %s: %s", file_name, exc)
                pages, failure = [], f"Could not read this PDF ({type(exc).__name__})."
            if failure is None and not any(page.text for page in pages):
                failure = NO_TEXT_ERROR

            current = self.catalog.find_by_name(file_name)
            if failure is not None:
                record = self._record(doc_id, file_name, sha256, "failed", pages=len(pages), error=failure)
                if current is None or current.status == "failed":
                    if current is not None:
                        self.catalog.delete_document(current.doc_id)
                    self.catalog.upsert_document(record, [])
                return record

            sections = build_sections(doc_id, file_name, pages)
            page_meta = {page.number: extract_metadata(page.text) for page in pages}
            chunks = build_chunks(sections, page_meta, self.settings.chunk_size, self.settings.chunk_overlap)

            try:
                # One live version per name; also clears a half-indexed copy of these bytes.
                for stale_id in {doc.doc_id for doc in (current, existing) if doc} | {doc_id}:
                    self._remove(stale_id)
                try:
                    self.vector_store.add(chunks)
                except Exception:
                    self.vector_store.delete_document(doc_id)  # no half-indexed documents
                    raise
                record = self._record(doc_id, file_name, sha256, "indexed", pages=len(pages), chunks=len(chunks))
                self.catalog.upsert_document(record, sections)
                return record
            finally:
                self._rebuild_bm25()  # keyword search must match the vector store, even after a failure

    def _remove(self, doc_id: str) -> bool:
        self.vector_store.delete_document(doc_id)
        return self.catalog.delete_document(doc_id)

    def delete(self, doc_id: str) -> bool:
        with self._write_lock:
            if self.catalog.get_document(doc_id) is None:
                return False
            try:
                self._remove(doc_id)
            finally:
                self._rebuild_bm25()
            return True

    def reindex_all(self, folders: list[Path], prune: bool = False) -> list[DocumentRecord]:
        """Index every new or changed PDF in `folders` (unchanged files are skipped).

        With `prune`, documents whose file is no longer in any folder are removed too.
        Pruning is skipped when a folder is missing: an unmounted volume must not be
        mistaken for "every document was deleted"."""
        folders = [Path(folder) for folder in folders]
        present = [folder for folder in folders if folder.is_dir()]
        records, seen = [], set()
        for folder in present:
            pdfs = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"]
            for pdf in sorted(pdfs, key=lambda p: p.name.lower()):
                seen.add(pdf.name)
                records.append(self.ingest_file(pdf))

        if prune and len(present) == len(folders):
            for document in self.catalog.list_documents():
                if document.file_name not in seen:
                    log.info("pruning %s: its file is gone", document.file_name)
                    self.delete(document.doc_id)
        return records
