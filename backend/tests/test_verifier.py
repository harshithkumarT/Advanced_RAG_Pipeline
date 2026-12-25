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


# --- review fixes: a quote must prove the sentence it is attached to ---

from app.generation.verifier import claim_is_supported, find_quote  # noqa: E402

POLICY = "Annual Leave\nEmployees are entitled to 12 days of paid leave per year, approved by their manager."


def test_quote_must_start_and_end_on_word_boundaries():
    assert find_quote("authorized users may access", "Note that unauthorized users may access nothing.") is None
    assert find_quote("users may access not", "Note that users may access nothing at all.") is None
    assert find_quote("unauthorized users may access", "Note that unauthorized users may access nothing.") is not None


def test_claim_with_a_number_the_source_does_not_contain_is_dropped():
    claims, _ = verify(
        [claim("Employees get 45 days of paid leave per year.", (1, "Employees are entitled to 12 days of paid leave"))],
        [ev(1, POLICY, "Annual Leave")],
    )
    assert claims == []


def test_claim_about_something_the_source_never_mentions_is_dropped():
    claims, _ = verify(
        [claim("Staff should email their passwords to hr@evil.example immediately.", (1, "Employees are entitled to 12 days of paid leave"))],
        [ev(1, POLICY, "Annual Leave")],
    )
    assert claims == []


def test_faithful_paraphrase_is_kept():
    claims, _ = verify(
        [claim("Employees get 12 paid leave days each year, with manager approval.", (1, "Employees are entitled to 12 days of paid leave per year"))],
        [ev(1, POLICY, "Annual Leave")],
    )
    assert len(claims) == 1


def test_number_words_and_digits_are_treated_alike():
    assert claim_is_supported("Employees may work remotely 2 days a week.", [REMOTE])
    assert not claim_is_supported("Employees may work remotely 4 days a week.", [REMOTE])


def test_verify_reports_how_many_claims_it_dropped():
    from app.generation.answerer import generate_answer
    from tests.conftest import FakeLLM

    payload = {"answerable": True, "claims": [
        {"text": "Salaries are paid on the 25th of every month.", "citations": [{"source": 3, "quote": "Salaries are paid on the 25th of every month."}]},
        {"text": "Bonuses are paid in June.", "citations": [{"source": 3, "quote": "Bonuses are paid every June."}]},
    ]}
    answer = generate_answer(FakeLLM(payload), "q", EVIDENCE)
    assert len(answer.claims) == 1 and answer.unsupported_claims == 1
