from app.generation.verifier import normalize, verify
from app.models import Citation, Claim, Evidence, Section

LEAVE = (
    "Leave Request API\nEmployees submit a leave re-\nquest using the endpoint\n"
    "POST  /api/leave-requests. The manager\u2019s approval is required within 3 days."
)
REMOTE = "Remote Work\nEmployees may work remotely up to two days per week with approval."
PAYROLL = "Payroll Schedule\nSalaries are paid on the 25th of every month."


def ev(index, text, heading):
    section = Section(section_id=f"d:{index}:0", doc_id="d", file_name="docs.pdf", page=index, heading=heading, text=text)
    return Evidence(index=index, section=section, score=1.0)


EVIDENCE = [ev(1, LEAVE, "Leave Request API"), ev(2, REMOTE, "Remote Work"), ev(3, PAYROLL, "Payroll Schedule")]


def claim(text, *cites):
    return Claim(text=text, citations=[Citation(source=s, quote=q) for s, q in cites])


def test_normalize_handles_pdf_artefacts():
    assert normalize("A  re-\nquest\u2019s \u201cName\u201d\n") == "a request's \"name\""


def test_exact_quote_passes():
    claims, sources = verify([claim("Paid on the 25th.", (3, "Salaries are paid on the 25th of every month."))], EVIDENCE)
    assert len(claims) == 1 and claims[0].citations[0].source == 1
    assert sources[0].number == 1 and sources[0].heading == "Payroll Schedule" and sources[0].page == 3


def test_quote_differing_only_by_whitespace_hyphenation_quotes_and_case_passes():
    quote = "employees submit a leave request using the endpoint POST /api/leave-requests. The manager's approval"
    claims, sources = verify([claim("Use the endpoint.", (1, quote))], EVIDENCE)
    assert len(claims) == 1
    assert sources[0].quotes[0] in LEAVE  # verbatim span of the original passage
    assert sources[0].quotes[0].startswith("Employees submit") and sources[0].quotes[0].endswith("approval")


def test_invented_quote_is_dropped_and_claim_without_support_goes_with_it():
    claims, sources = verify([claim("Leave is unlimited.", (1, "Employees have unlimited annual leave."))], EVIDENCE)
    assert claims == [] and sources == []


def test_quote_from_the_wrong_source_is_dropped():
    claims, _ = verify([claim("Paid on the 25th.", (2, "Salaries are paid on the 25th of every month."))], EVIDENCE)
    assert claims == []


def test_unknown_source_number_is_dropped_but_valid_citation_keeps_the_claim():
    claims, sources = verify(
        [claim("Remote two days.", (9, "two days per week"), (2, "work remotely up to two days per week"))], EVIDENCE
    )
    assert len(claims) == 1 and [c.source for c in claims[0].citations] == [1]
    assert len(sources) == 1


def test_too_short_quote_is_dropped():
    claims, _ = verify([claim("It is the 25th.", (3, "the 25th"))], EVIDENCE)
    assert claims == []


def test_sources_are_renumbered_by_first_use_and_only_cited_ones_returned():
    claims, sources = verify(
        [
            claim("Paid on the 25th.", (3, "Salaries are paid on the 25th of every month.")),
            claim("Use the endpoint.", (1, "POST /api/leave-requests")),
            claim("Paid monthly.", (3, "paid on the 25th of every month")),
        ],
        EVIDENCE,
    )
    assert [c.citations[0].source for c in claims] == [1, 2, 1]
    assert [(s.number, s.heading) for s in sources] == [(1, "Payroll Schedule"), (2, "Leave Request API")]
    assert len(sources[0].quotes) == 2
    assert sources[0].passage == PAYROLL


def test_duplicate_quotes_are_not_repeated():
    q = "Salaries are paid on the 25th of every month."
    _, sources = verify([claim("A.", (3, q)), claim("B.", (3, q))], EVIDENCE)
    assert len(sources[0].quotes) == 1
