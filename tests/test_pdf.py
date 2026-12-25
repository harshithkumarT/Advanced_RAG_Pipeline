from app.ingest.headings import split_sections
from app.ingest.pdf import clean_text, extract_metadata, file_sha256, load_pages
from tests.conftest import POLICY_PDF, SAMPLES_PDF

# The section titles the previous version of this project hardcoded.
KNOWN_HEADINGS = [
    "System Overview", "Technology Stack", "API Authentication", "Leave Request API", "Backup and Availability",
    "Expense Reimbursement Policy", "Approval Limits", "Payroll Schedule", "Purchase and Vendor Payments", "Budget Review",
    "Working Hours and Attendance", "Annual and Sick Leave", "Remote Work", "Code of Conduct", "Learning and Development",
    "Working Hours", "Annual Leave", "Sick Leave", "Work From Home", "Salary",
]


def test_clean_text_collapses_spaces_and_blank_lines():
    assert clean_text("a  \t b\n\n\n c \n") == "a b\nc"


def test_metadata_is_read_from_the_document_header_line():
    meta = extract_metadata("Document ID: FIN-001 | Department: Finance | Version: 1.0\nBody")
    assert meta == {"category": "Finance", "document_id": "FIN-001", "department": "Finance", "version": "1.0"}


def test_metadata_defaults_and_company_policy_category():
    assert extract_metadata("nothing here") == {"category": "General", "document_id": "N/A", "department": "N/A", "version": "N/A"}
    assert extract_metadata("TechNova\nCompany Policy\nWorking Hours")["category"] == "Company Policy"


def test_load_pages_returns_numbered_pages_with_text():
    pages = load_pages(SAMPLES_PDF)
    assert [p.number for p in pages] == [1, 2, 3, 4]
    assert "POST /api/leave-requests" in pages[1].text
    assert "Leave Request API" in pages[1].emphasized


def test_every_known_section_title_is_detected_without_a_hardcoded_list():
    found, present = set(), set()
    for pdf in (POLICY_PDF, SAMPLES_PDF):
        for page in load_pages(pdf):
            lines = page.text.split("\n")
            present |= {h for h in KNOWN_HEADINGS if h in lines}
            found |= {heading for heading, _ in split_sections(page.text, page.emphasized)}
    assert len(present) == 20
    assert present <= found


def test_table_rows_are_not_mistaken_for_headings():
    page = load_pages(SAMPLES_PDF)[1]
    headings = [h for h, _ in split_sections(page.text, page.emphasized)]
    assert "Layer Technology Purpose" not in headings
    stack = dict(split_sections(page.text, page.emphasized))["Technology Stack"]
    assert "PostgreSQL" in stack


def test_file_hash_is_stable_and_differs_between_files():
    assert file_sha256(POLICY_PDF) == file_sha256(POLICY_PDF) != file_sha256(SAMPLES_PDF)
    assert len(file_sha256(POLICY_PDF)) == 64
