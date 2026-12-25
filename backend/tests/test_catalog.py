from app.index.catalog import Catalog
from app.models import DocumentRecord, Section


def record(doc_id="d1", name="a.pdf"):
    return DocumentRecord(
        doc_id=doc_id, file_name=name, sha256="x" * 64, pages=1, chunks=2,
        status="indexed", error=None, indexed_at="2026-12-25T00:00:00+00:00",
    )


def section(doc_id="d1"):
    return Section(section_id=f"{doc_id}:1:0", doc_id=doc_id, file_name="a.pdf", page=1, heading="H", text="body")


def test_round_trip_survives_reload(tmp_path):
    path = tmp_path / "nested" / "catalog.json"
    Catalog(path).upsert_document(record(), [section()])
    reloaded = Catalog(path)
    assert reloaded.list_documents() == [record()]
    assert reloaded.get_section("d1:1:0") == section()
    assert reloaded.find_by_name("a.pdf").doc_id == "d1"


def test_delete_removes_document_and_its_sections_only(tmp_path):
    catalog = Catalog(tmp_path / "catalog.json")
    catalog.upsert_document(record("d1", "a.pdf"), [section("d1")])
    catalog.upsert_document(record("d2", "b.pdf"), [section("d2")])
    assert catalog.delete_document("d1") is True
    assert catalog.get_document("d1") is None and catalog.get_section("d1:1:0") is None
    assert catalog.get_section("d2:1:0") is not None
    assert catalog.delete_document("d1") is False


def test_upsert_replaces_old_sections_of_same_document(tmp_path):
    catalog = Catalog(tmp_path / "catalog.json")
    old = section()
    catalog.upsert_document(record(), [old, old.model_copy(update={"section_id": "d1:1:1"})])
    catalog.upsert_document(record(), [old])
    assert catalog.get_section("d1:1:1") is None


def test_corrupt_file_is_reported_not_silently_emptied(tmp_path):
    import pytest

    path = tmp_path / "catalog.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="catalog"):
        Catalog(path)
