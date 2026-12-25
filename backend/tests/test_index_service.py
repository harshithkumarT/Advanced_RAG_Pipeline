import shutil

import pytest
from pypdf import PdfWriter

from tests.conftest import POLICY_PDF, SAMPLES_PDF


def test_ingest_indexes_chunks_sections_and_records_the_document(index_service):
    record = index_service.ingest_file(POLICY_PDF)
    assert record.status == "indexed" and record.error is None
    assert record.file_name == "TechNova_Company_Policy.pdf"
    assert record.pages >= 1 and record.chunks == index_service.vector_store.count() > 0
    chunk = index_service.vector_store.all_chunks()[0]
    assert index_service.catalog.get_section(chunk.section_id) is not None
    assert index_service.catalog.list_documents() == [record]


def test_ingesting_the_same_file_twice_changes_nothing(index_service):
    first = index_service.ingest_file(POLICY_PDF)
    count = index_service.vector_store.count()
    second = index_service.ingest_file(POLICY_PDF)
    assert second == first
    assert index_service.vector_store.count() == count
    assert len(index_service.catalog.list_documents()) == 1


def test_changed_file_with_same_name_replaces_the_old_version(index_service, tmp_path):
    target = tmp_path / "handbook.pdf"
    shutil.copy(POLICY_PDF, target)
    old = index_service.ingest_file(target)
    shutil.copy(SAMPLES_PDF, target)
    new = index_service.ingest_file(target)
    assert new.doc_id != old.doc_id
    assert [d.doc_id for d in index_service.catalog.list_documents()] == [new.doc_id]
    assert {c.doc_id for c in index_service.vector_store.all_chunks()} == {new.doc_id}
    assert index_service.vector_store.count() == new.chunks


def test_delete_removes_chunks_sections_and_keyword_hits(index_service):
    record = index_service.ingest_file(POLICY_PDF)
    section_id = index_service.vector_store.all_chunks()[0].section_id
    assert index_service.bm25.search("leave", 3, None)
    assert index_service.delete(record.doc_id) is True
    assert index_service.vector_store.count() == 0
    assert index_service.catalog.get_section(section_id) is None
    assert index_service.bm25.search("leave", 3, None) == []
    assert index_service.delete(record.doc_id) is False


def test_keyword_index_sees_newly_ingested_documents(index_service):
    assert index_service.bm25.search("leave", 3, None) == []
    index_service.ingest_file(POLICY_PDF)
    assert index_service.bm25.search("leave", 3, None)


def test_pdf_without_text_is_recorded_as_failed_and_not_indexed(index_service, tmp_path):
    blank = tmp_path / "scan.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with open(blank, "wb") as fh:
        writer.write(fh)
    record = index_service.ingest_file(blank)
    assert record.status == "failed"
    assert record.error == "No extractable text (scanned PDF?)"
    assert index_service.vector_store.count() == 0
    assert index_service.catalog.get_document(record.doc_id).status == "failed"


def test_unreadable_pdf_is_recorded_as_failed(index_service, tmp_path):
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.4 this is not really a pdf")
    record = index_service.ingest_file(broken)
    assert record.status == "failed" and record.error
    assert index_service.vector_store.count() == 0


def test_explicit_file_name_overrides_the_path_name(index_service, tmp_path):
    target = tmp_path / "tmpabc123"
    shutil.copy(POLICY_PDF, target)
    assert index_service.ingest_file(target, file_name="Policy.pdf").file_name == "Policy.pdf"


def test_reindex_all_ingests_every_pdf_in_the_folders(index_service, tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    shutil.copy(POLICY_PDF, folder / "a.pdf")
    shutil.copy(SAMPLES_PDF, folder / "b.pdf")
    records = index_service.reindex_all([folder, tmp_path / "missing"])
    assert sorted(r.file_name for r in records) == ["a.pdf", "b.pdf"]
    assert index_service.vector_store.count() == sum(r.chunks for r in records)


def test_vector_search_honours_filters(index_service):
    a = index_service.ingest_file(POLICY_PDF)
    index_service.ingest_file(SAMPLES_PDF)
    hits = index_service.vector_store.search("leave policy", 10, {"doc_id": a.doc_id})
    assert hits and {h.chunk.doc_id for h in hits} == {a.doc_id}


# --- review fixes ---

def _blank_pdf(path):
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with open(path, "wb") as fh:
        writer.write(fh)
    return path


def test_failed_new_version_does_not_destroy_the_working_document(index_service, tmp_path):
    good = tmp_path / "good" / "handbook.pdf"
    good.parent.mkdir()
    shutil.copy(POLICY_PDF, good)
    old = index_service.ingest_file(good)
    count = index_service.vector_store.count()

    bad = _blank_pdf(tmp_path / "handbook.pdf")
    result = index_service.ingest_file(bad)

    assert result.status == "failed"
    assert index_service.vector_store.count() == count
    assert index_service.catalog.find_by_name("handbook.pdf").doc_id == old.doc_id
    assert index_service.bm25.search("leave", 3, None)


def test_record_marked_indexed_but_missing_its_chunks_is_reindexed(index_service):
    record = index_service.ingest_file(POLICY_PDF)
    index_service.vector_store.delete_document(record.doc_id)  # simulate a crash mid-removal
    again = index_service.ingest_file(POLICY_PDF)
    assert again.status == "indexed" and index_service.vector_store.count() == again.chunks > 0


def test_keyword_index_is_rebuilt_even_when_storing_the_new_version_fails(index_service, tmp_path, monkeypatch):
    target = tmp_path / "handbook.pdf"
    shutil.copy(POLICY_PDF, target)
    index_service.ingest_file(target)
    shutil.copy(SAMPLES_PDF, target)

    def boom(chunks):
        raise RuntimeError("disk full")

    monkeypatch.setattr(index_service.vector_store, "add", boom)
    with pytest.raises(RuntimeError):
        index_service.ingest_file(target)
    # whatever is searchable by keyword must still exist in the vector store
    stored = {c.chunk_id for c in index_service.vector_store.all_chunks()}
    assert {r.chunk.chunk_id for r in index_service.bm25.search("leave salary", 20, None)} <= stored


def test_searching_does_not_wait_for_an_ingest_in_progress(index_service):
    import threading

    index_service.ingest_file(POLICY_PDF)
    done = threading.Event()

    def search():
        index_service.bm25.search("leave", 3, None)
        done.set()

    with index_service._write_lock:  # an ingest is running
        threading.Thread(target=search, daemon=True).start()
        assert done.wait(timeout=5), "search blocked behind the ingest lock"


def test_reindex_finds_pdfs_whatever_the_case_of_the_extension(index_service, tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    shutil.copy(POLICY_PDF, folder / "UPPER.PDF")
    assert [r.file_name for r in index_service.reindex_all([folder])] == ["UPPER.PDF"]


def test_prune_is_skipped_when_a_source_folder_is_missing(index_service, tmp_path):
    """An unmounted volume must not be read as 'every document was deleted'."""
    folder = tmp_path / "docs"
    folder.mkdir()
    shutil.copy(POLICY_PDF, folder / "a.pdf")
    index_service.reindex_all([folder], prune=True)
    assert len(index_service.catalog.list_documents()) == 1
    index_service.reindex_all([tmp_path / "not-mounted"], prune=True)
    assert len(index_service.catalog.list_documents()) == 1
    (folder / "a.pdf").unlink()
    index_service.reindex_all([folder], prune=True)
    assert index_service.catalog.list_documents() == []
    assert index_service.vector_store.count() == 0
