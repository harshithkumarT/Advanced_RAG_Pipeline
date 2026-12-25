from app.ingest.chunking import build_chunks, build_sections
from app.ingest.pdf import Page

PAGES = [
    Page(number=1, text="Document ID: HR-001\nRemote Work\n" + "Employees may work remotely. " * 45),
    Page(number=2, text="Code of Conduct\nTreat colleagues with respect."),
]
META = {
    1: {"category": "Employee Handbook", "document_id": "HR-001", "department": "HR", "version": "1.0"},
    2: {"category": "General", "document_id": "N/A", "department": "N/A", "version": "N/A"},
}


def build():
    sections = build_sections("abc123", "handbook.pdf", PAGES)
    return sections, build_chunks(sections, META, chunk_size=500, chunk_overlap=100)


def test_section_ids_are_doc_page_index():
    sections, _ = build()
    assert [s.section_id for s in sections] == ["abc123:1:0", "abc123:1:1", "abc123:2:0"]
    assert sections[1].heading == "Remote Work" and sections[1].page == 1


def test_ids_are_deterministic():
    _, a = build()
    _, b = build()
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert len({c.chunk_id for c in a}) == len(a)


def test_chunks_point_at_existing_sections_and_respect_size():
    sections, chunks = build()
    ids = {s.section_id for s in sections}
    assert all(c.section_id in ids for c in chunks)
    assert all(len(c.text) <= 500 for c in chunks)
    assert all(c.chunk_id.startswith(c.section_id + ":") for c in chunks)


def test_long_section_is_split_into_several_chunks():
    _, chunks = build()
    assert len([c for c in chunks if c.section_id == "abc123:1:1"]) >= 3


def test_page_without_document_id_inherits_previous_page_metadata():
    _, chunks = build()
    page2 = [c for c in chunks if c.page == 2]
    assert page2 and all(c.document_id == "HR-001" and c.category == "Employee Handbook" for c in page2)
