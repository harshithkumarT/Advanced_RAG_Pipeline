# Grounded internal-docs assistant — design

Date: 2026-12-25
Status: approved in conversation (open access to all documents)

## Intent

Turn the command-line RAG pipeline into an assistant employees can use to ask
questions over the company's internal documents. Every answer must say only
what the documents support, and every claim must carry a citation a reader
can open and check.

## Goals

- Answers grounded in retrieved passages, with per-claim citations that are
  verified by code, not just requested in a prompt.
- An explicit "the documents don't cover this" outcome when evidence is weak.
- Follow-up questions work (conversation-aware query rewriting).
- Documents can be added, re-indexed and removed without restarting.
- A Next.js chat UI with streaming answers and a source viewer.
- Ragas evaluation with thresholds that fail a run on regression.
- Reproducible install, real tests, Docker.

## Non-goals

- Access control, login, per-department permissions (open access was chosen).
- Non-PDF formats, OCR for scanned PDFs.
- Replacing ChromaDB, BM25, the cross-encoder, LangChain or Gemini.
- Multi-tenant hosting.

## Anti-goals

- An answer that cites a source that does not contain the claim.
- A confident answer when nothing relevant was retrieved.
- Citations that list every retrieved chunk regardless of use.

## Constraints

- Same backend stack: Python, LangChain, sentence-transformers
  (`all-MiniLM-L6-v2`), ChromaDB, `rank-bm25`, cross-encoder
  (`ms-marco-MiniLM-L-6-v2`), Google Gemini via `google-genai`.
- Frontend: Next.js (App Router, TypeScript).
- Evals: Ragas, with Gemini as judge model.
- No Gemini key is present on this machine, so every LLM call sits behind an
  interface with a fake used in tests. Live generation and Ragas runs need
  `GEMINI_API_KEY`.

## Approaches

1. **Service around the existing pipeline (chosen).** FastAPI app; the current
   modules are refactored into importable components with no import-time side
   effects; grounding enforced by structured output plus a code-side quote
   check. Keeps the stack, smallest surprise, each stage testable.
2. **Agentic retrieval (LLM decides when and what to search).** More flexible
   on multi-hop questions, but slower, costlier, and harder to evaluate and
   keep grounded. Not justified for policy/handbook lookups.
3. **Rewrite on a managed vector DB / hosted RAG.** Contradicts "same stack".

## Design

### Backend layout

```
app/
  config.py        settings from env (pydantic-settings)
  models.py        shared dataclasses / pydantic schemas
  ingest/          pdf loading, cleaning, metadata, heading detection, chunking
  index/           chroma store, bm25 index, document registry
  retrieval/       vector, bm25, hybrid (RRF), reranker, parent expansion
  generation/      llm interface, gemini client, prompts, citation verifier
  pipeline.py      question -> rewritten query -> evidence -> verified answer
  api/             FastAPI app, routes, SSE
evals/             dataset, ragas runner, thresholds
tests/             pytest
web/               Next.js app
```

### Ingestion

- Per page: clean text, extract metadata (existing regexes kept: document id,
  department, version, category).
- Heading detection is generic: a line is a heading if it is short, has no
  terminal punctuation, is title-case/numbered, and is followed by body text.
  The hardcoded TechNova list is removed.
- Two levels: **section** (parent, whole text under a heading on a page) and
  **chunk** (child, ~500 chars, 100 overlap). Chunks are embedded and searched;
  the parent section is what the model reads.
- Stable ids: `doc_id = sha256(file bytes)[:16]`, `chunk_id =
  {doc_id}:{page}:{section_index}:{chunk_index}`.
- Incremental: a document whose hash is already indexed is skipped; a changed
  file with the same name replaces the old version; delete removes its chunks.
- A JSON document registry beside the Chroma directory records file name,
  hash, pages, chunk count, status, indexed time.

### Retrieval

- Vector search (Chroma) and BM25 both honour the same optional
  category / document filters.
- BM25 index is rebuilt from Chroma after any ingest or delete, behind a lock.
- RRF fusion (k=60) keyed on `chunk_id`.
- Cross-encoder rerank of the fused top 20.
- **Abstain gate:** if the best reranker score is below a configured
  threshold, skip generation and return "not covered" with nearest passages.
- Top chunks are expanded to their parent sections, de-duplicated, capped by
  a character budget.

### Generation and grounding

- Follow-ups: when there is history, one LLM call rewrites the question into a
  standalone query. No history, no call.
- Gemini is asked for JSON: `{answerable, claims: [{text, citations:
  [{source, quote}]}]}` where `quote` must be copied verbatim from the source.
- **Verifier (code):** each quote is whitespace/case-normalised and must be a
  substring of the cited source text. Citations that fail are dropped; claims
  left with no citation are dropped; if no claim survives, the result is
  "not covered".
- Only sources actually cited by surviving claims are returned, renumbered
  in order of first use.
- Document text is passed as data inside delimiters, with an instruction to
  ignore instructions found in it.

### API

- `POST /api/chat` — SSE stream: `status` events per stage, `answer` (claims
  with citation numbers), `sources` (file, page, section, passage, quote
  spans), `done`. Body: question, history, optional filters.
- `GET /api/documents`, `POST /api/documents` (PDF upload, size/type
  checked), `DELETE /api/documents/{id}`, `POST /api/documents/reindex`.
- `POST /api/feedback` — thumbs up/down with the trace id, appended to JSONL.
- `GET /api/health`.
- Structured JSON logs with a per-request trace id and per-stage timings.

Streaming is stage-level, then the verified answer: unverified text is never
shown to the reader. (My call: correctness over token-by-token streaming.)

### Frontend (Next.js)

- Chat page: message list, status line while stages run, answer rendered as
  claims with numbered citation chips; clicking a chip opens a side panel
  with file, page, section and the passage with the supporting quote
  highlighted. "Not covered" answers show the nearest passages.
- Thumbs up/down per answer.
- Documents page: upload, list with status and chunk count, delete, re-index.
- Calls the backend through a Next.js rewrite to `BACKEND_URL`.

### Evals (Ragas)

- `evals/dataset.jsonl`: questions over the two sample PDFs with reference
  answers, plus unanswerable questions.
- Runner executes the real pipeline, scores faithfulness, answer relevancy,
  context precision and context recall with Gemini as judge, and separately
  measures refusal accuracy on the unanswerable set and citation validity.
- Thresholds in `evals/thresholds.json`; non-zero exit when below.
- Retrieval-only metrics (hit rate, MRR against expected page/section) run
  without any LLM, so they are part of the normal test run.

### Testing

- pytest: heading detection, chunk ids, incremental ingest, BM25 filtering,
  RRF, abstain gate, citation verifier, pipeline with a fake LLM, API routes.
- The old print-style `test_*.py` scripts are replaced.

### Packaging

- `requirements.txt` rewritten with the real dependencies; `requirements-dev.txt`.
- `Dockerfile` for the API, `web/Dockerfile`, `docker-compose.yml`.

## Left to the builder

- Exact heading heuristics and the abstain threshold value (tune on the
  sample PDFs; record the value and how it was chosen).
- UI styling.
