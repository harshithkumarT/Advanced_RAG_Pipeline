import pytest

from app.ingest.headings import is_heading, split_sections

BODY = "Employees submit requests through the portal."


@pytest.mark.parametrize(
    "line",
    ["Leave Request API", "Annual and Sick Leave", "3.2 Remote Work", "Salary"],
)
def test_title_like_lines_followed_by_body_are_headings(line):
    assert is_heading(line, BODY)


@pytest.mark.parametrize(
    "line",
    [
        "Department: Engineering | Version: 1.2",
        "Employees must submit requests two weeks in advance.",
        "POST /api/leave-requests",
        "Document ID: TECH-001",
        "12",
        "- Annual leave: 20 days",
        "the remaining balance carries over",
    ],
)
def test_metadata_sentences_and_code_are_not_headings(line):
    assert not is_heading(line, BODY)


def test_last_line_of_page_is_not_a_heading():
    assert not is_heading("Remote Work", None)
    assert not is_heading("Remote Work", "   ")


def test_split_sections_puts_preamble_under_general():
    page = "\n".join(
        [
            "Document ID: HR-001",
            "Remote Work",
            "Employees may work remotely two days a week.",
            "Code of Conduct",
            "Treat colleagues with respect.",
        ]
    )
    sections = split_sections(page)
    assert [h for h, _ in sections] == ["General", "Remote Work", "Code of Conduct"]
    assert sections[1][1] == "Remote Work\nEmployees may work remotely two days a week."


def test_split_sections_without_headings_is_one_general_section():
    assert split_sections("just one line of text.") == [("General", "just one line of text.")]


def test_split_sections_of_empty_page_is_empty():
    assert split_sections("  \n ") == []


# --- typography available: bold / larger lines decide, wording does not ---

def test_with_typography_only_emphasised_lines_are_headings():
    assert is_heading("Layer Technology Purpose", BODY, emphasized=False) is False
    assert is_heading("How we handle refunds and returns", BODY, emphasized=True) is True
    assert is_heading("Important: read this whole paragraph before you sign anything at all today.", BODY, emphasized=True) is False


def test_split_sections_uses_emphasised_lines_when_given():
    page = "Technology Stack\nLayer Technology Purpose\nFrontend React Renders the portal.\nAPI Authentication\nClients send a token."
    sections = split_sections(page, emphasized={"Technology Stack", "API Authentication"})
    assert [h for h, _ in sections] == ["Technology Stack", "API Authentication"]
    assert "Layer Technology Purpose" in sections[0][1]


def test_stacked_headings_collapse_into_the_last_one():
    page = "TechNova Solutions\nSample Knowledge Base\nA fictional training dataset."
    sections = split_sections(page, emphasized={"TechNova Solutions", "Sample Knowledge Base"})
    assert sections == [("Sample Knowledge Base", "TechNova Solutions\nSample Knowledge Base\nA fictional training dataset.")]


def test_three_stacked_headings_collapse_without_typography_too():
    page = "Company Handbook\nPeople Team\nRemote Work\nEmployees may work remotely."
    assert [h for h, _ in split_sections(page)] == ["Remote Work"]
