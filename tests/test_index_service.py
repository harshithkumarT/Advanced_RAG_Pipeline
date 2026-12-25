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
