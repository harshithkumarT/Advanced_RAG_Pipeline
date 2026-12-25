"""The record of what is indexed: documents and the sections the model reads.

One JSON file, rewritten atomically. Chroma holds the searchable chunks; this
holds everything needed to show and cite them.
"""

import json
import os
import tempfile
import threading
from pathlib import Path

from app.models import DocumentRecord, Section


class Catalog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._documents: dict[str, DocumentRecord] = {}
        self._sections: dict[str, Section] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self._documents = {k: DocumentRecord(**v) for k, v in raw.get("documents", {}).items()}
            self._sections = {k: Section(**v) for k, v in raw.get("sections", {}).items()}
        except (ValueError, TypeError) as exc:
            # Refuse to start rather than overwrite a damaged record of what is indexed.
            raise RuntimeError(f"The document catalog at {self.path} is unreadable: {exc}") from exc

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "documents": {k: v.model_dump() for k, v in self._documents.items()},
            "sections": {k: v.model_dump() for k, v in self._sections.items()},
        }
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def list_documents(self) -> list[DocumentRecord]:
        with self._lock:
            return sorted(self._documents.values(), key=lambda d: (d.file_name.lower(), d.doc_id))

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        with self._lock:
            return self._documents.get(doc_id)

    def find_by_name(self, file_name: str) -> DocumentRecord | None:
        with self._lock:
            return next((d for d in self._documents.values() if d.file_name == file_name), None)

    def find_by_hash(self, sha256: str) -> DocumentRecord | None:
        with self._lock:
            return next((d for d in self._documents.values() if d.sha256 == sha256), None)

    def get_section(self, section_id: str) -> Section | None:
        with self._lock:
            return self._sections.get(section_id)

    def upsert_document(self, record: DocumentRecord, sections: list[Section]) -> None:
        with self._lock:
            self._drop_sections(record.doc_id)
            self._documents[record.doc_id] = record
            for section in sections:
                self._sections[section.section_id] = section
            self._save()

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            if doc_id not in self._documents:
                return False
            del self._documents[doc_id]
            self._drop_sections(doc_id)
            self._save()
            return True

    def _drop_sections(self, doc_id: str) -> None:
        for section_id in [k for k, s in self._sections.items() if s.doc_id == doc_id]:
            del self._sections[section_id]
