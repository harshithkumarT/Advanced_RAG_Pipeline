from app.index.bm25 import BM25Index, tokenize
from app.models import Chunk


def chunk(i, text, category="General", doc_id="d1"):
    return Chunk(
        chunk_id=f"{doc_id}:1:0:{i}", section_id=f"{doc_id}:1:0", doc_id=doc_id, file_name="a.pdf",
        page=1, heading="H", text=text, category=category, document_id="N/A", department="N/A", version="N/A",
    )


CHUNKS = [
    chunk(0, "Expense reimbursement requires manager approval.", "Finance"),
    chunk(1, "Submit leave via POST /api/leave-requests endpoint."),
    chunk(2, "Payroll approval happens on the 25th.", "Finance", doc_id="d2"),
    chunk(3, "Remote work is allowed two days a week."),
]


def test_tokenizer_keeps_technical_tokens():
    assert tokenize("API endpoint: POST /api/leave-requests uses Node.js.") == [
        "api", "endpoint", "post", "/api/leave-requests", "uses", "node.js",
    ]


def test_empty_corpus_returns_nothing():
    assert BM25Index([]).search("anything", 3, None) == []


def test_keyword_match_ranks_first_and_zero_scores_are_dropped():
    results = BM25Index(CHUNKS).search("/api/leave-requests", 3, None)
    assert [r.chunk.chunk_id for r in results] == ["d1:1:0:1"]
    assert results[0].score > 0


def test_where_filter_restricts_results():
    results = BM25Index(CHUNKS).search("approval", 5, {"category": "Finance"})
    assert {r.chunk.chunk_id for r in results} == {"d1:1:0:0", "d2:1:0:2"}
    only_d2 = BM25Index(CHUNKS).search("approval", 5, {"category": "Finance", "doc_id": "d2"})
    assert [r.chunk.chunk_id for r in only_d2] == ["d2:1:0:2"]


def test_question_with_no_tokens_returns_nothing():
    assert BM25Index(CHUNKS).search("?!", 3, None) == []
