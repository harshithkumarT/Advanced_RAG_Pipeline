from app.ingest.headings import split_sections
from app.ingest.pdf import load_pages
from evals.retrieval_eval import load_rows
from tests.conftest import DATA


def test_rows_are_well_formed_and_ids_unique():
    rows = load_rows()
    assert len({r["id"] for r in rows}) == len(rows)
    assert sum(r["answerable"] for r in rows) >= 20
    assert sum(not r["answerable"] for r in rows) >= 6
    for row in rows:
        assert row["question"].strip().endswith("?")
        if row["answerable"]:
            assert row["reference"] and row["expected"]
        else:
            assert row["reference"] is None and row["expected"] == []


def test_every_expected_section_really_exists_in_the_documents():
    real = set()
    for pdf in DATA.glob("*.pdf"):
        for page in load_pages(pdf):
            real |= {(pdf.name, heading) for heading, _ in split_sections(page.text, page.emphasized)}
    for row in load_rows():
        for item in row["expected"]:
            assert (item["file"], item["heading"]) in real, row["id"]
