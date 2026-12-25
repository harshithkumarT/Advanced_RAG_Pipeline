# Docs Assistant

Ask questions about internal company documents and get answers in which every
sentence is checked against the passage it cites. When the documents do not
cover a question, the assistant says so instead of guessing.

- **Backend:** Python, FastAPI, LangChain, ChromaDB, BM25, a cross-encoder reranker, Google Gemini or Groq
- **Frontend:** Next.js (App Router, TypeScript)
- **Evals:** Ragas, plus retrieval metrics that need no language model

## How an answer is produced

```text
question
  └─ follow-up? rewrite into a standalone question (Gemini)
       └─ search: semantic (ChromaDB) + keyword (BM25+), same filters on both
            └─ merge with Reciprocal Rank Fusion
                 └─ rerank the top 20 with a cross-encoder
                      ├─ best score below the threshold → "The documents don't cover this."
                      └─ expand the best passages to their whole sections
                           └─ Gemini returns claims, each with a verbatim quote
                                └─ every quote is checked against its source in code
                                     └─ unsupported claims are dropped; only cited sources are shown
```

Three things keep answers grounded:

1. **Refusal gate.** If the best reranked passage scores below `ABSTAIN_THRESHOLD`,
   the model is never called.
2. **Structured answers.** The model must return one sentence per claim, each with a
   source number and a quote copied from that source.
3. **Verification in code.** A quote counts only if it appears in the cited source
   (ignoring line breaks, spacing, hyphenation across lines, curly quotes and case).
   The sentence itself is then compared with the passages it cites: every number,
   e-mail address and path in it must occur there, and so must at least half of its
   meaningful words. Sentences that fail are removed. If none survive, the answer is a
   refusal.

These checks are lexical. They stop invented figures and off-topic sentences, but they
cannot prove that a paraphrase means the same as its source; the Ragas faithfulness
score is the measure of that.

## Run it with Docker

```bash
cp backend/.env.example backend/.env        # then set GEMINI_API_KEY (or LLM_PROVIDER=groq and GROQ_API_KEY)
docker compose up --build
```

- Web UI: http://localhost:3000
- API health: http://localhost:8000/api/health (reachable from this machine only)

Open **Documents** and choose **Re-index all** to load the two sample PDFs in `backend/data/`,
or upload your own. Both models are baked into the API image, so start-up needs no
network access; the API starts listening once they are loaded (about 20 seconds).

## Run it without Docker

```bash
cd backend
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt        # Windows: .venv\Scripts\pip
cp .env.example .env                                  # set GEMINI_API_KEY, or LLM_PROVIDER=groq and GROQ_API_KEY
.venv/bin/uvicorn app.api.main:app --port 8000
```

In a second terminal:

```bash
cd frontend
npm install
npm run dev                                           # http://localhost:3000
```

On Windows machines where Application Control (Smart App Control) blocks unsigned
native libraries, PyTorch and ChromaDB will not load in a local virtual environment.
Use Docker there, including for tests (see below).

## Configuration

Set in `backend/.env` or the environment.

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_PROVIDER` | `gemini` | Who writes the answers: `gemini` or `groq` |
| `LLM_TIMEOUT_S` | `30` | Time limit per model request |
| `GEMINI_API_KEY` | none | Required when the provider is `gemini` |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Model used for answers and for rewriting follow-up questions |
| `GEMINI_FALLBACK_MODEL` | `gemini-3.5-flash-lite` | Used for the second attempt when the main model fails or is overloaded |
| `GROQ_API_KEY` | none | Required when the provider is `groq` |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Same role as `GEMINI_MODEL`, for Groq |
| `GROQ_FALLBACK_MODEL` | `openai/gpt-oss-20b` | Same role as `GEMINI_FALLBACK_MODEL`, for Groq |
| `JUDGE_PROVIDER` | same as `LLM_PROVIDER` | Provider of the model that scores answers in the Ragas evaluation |
| `JUDGE_MODEL` | that provider's main model | Model that scores answers in the Ragas evaluation |
| `ABSTAIN_THRESHOLD` | `-1.5` | Reranker score below which the assistant refuses |
| `CHROMA_DIR` | `chroma_db` | Vector index |
| `STORAGE_DIR` | `storage` | Catalog, uploads, feedback log |
| `MAX_UPLOAD_MB` | `25` | Upload size limit |
| `CORS_ORIGINS` | `["http://localhost:3000"]` | Only needed if the browser calls the API directly |

Web app (`frontend/.env.example`): `BACKEND_URL` is where `/api` requests are forwarded.
It is read at build time.

## API

| Method and path | Purpose |
| --- | --- |
| `POST /api/chat` | Server-sent events: `trace`, `status`, then `answer` or `error`, then `done` |
| `GET /api/documents` | Indexed documents |
| `POST /api/documents` | Upload a PDF (multipart field `file`). Returns a job; indexing runs in the background |
| `DELETE /api/documents/{doc_id}` | Remove a document |
| `POST /api/documents/reindex` | Returns a job that indexes new or changed PDFs in `backend/data/` and the uploads folder, and removes documents whose file is gone |
| `GET /api/documents/jobs/{job_id}` | Progress of an upload or re-index: `pending`, `done` or `failed` |
| `POST /api/feedback` | Record a thumbs up or down for an answer |
| `GET /api/health` | Document and passage counts, whether a model key is configured |

Every request is logged as one JSON line with a trace id; chat requests also log
whether the assistant refused, the top relevance score and per-stage timings.

## Tests

```bash
cd backend
pytest                 # unit and API tests; language model, embeddings and reranker are faked
pytest -m models       # retrieval quality with the real embedding and reranking models

cd ../frontend
npm test               # stream parsing and quote highlighting
```

With Docker:

```bash
docker build --target dev -t ragdocs-dev backend
docker run --rm -v "$PWD/backend:/srv" -v ragdocs-models:/models -w /srv ragdocs-dev python -m pytest
docker run --rm -v "$PWD/backend:/srv" -v ragdocs-models:/models -w /srv ragdocs-dev python -m pytest -m models
```

## Continuous integration

`.github/workflows/ci.yml` runs on every pull request and on pushes to `main`: backend
tests, retrieval quality with the real models, the retrieval eval thresholds, and the
frontend lint, tests and build. The Ragas run is not part of it because it needs a
model API key.

## Evaluation

`backend/evals/dataset.jsonl` holds 30 questions the sample PDFs answer (with reference answers
and the section that contains each) and 8 plausible questions they do not answer.

```bash
cd backend
python -m evals.retrieval_eval     # no API key needed
python -m evals.run_ragas          # needs the provider's API key; --limit N for a quick run
```

With Docker (the key is read from `backend/.env`; the index is built inside the
container, so the local one is left alone):

```bash
docker run --rm -v "$PWD/backend:/srv" -v ragdocs-models:/models -w /srv \
  -e CHROMA_DIR=/tmp/chroma -e STORAGE_DIR=/tmp/storage \
  ragdocs-dev python -m evals.run_ragas --limit 5
```

`run_ragas` makes a few hundred model requests for the whole dataset (one answer plus
about ten judge calls per question). Free-tier keys have per-model daily caps below
that: 20 requests a day for `gemini-3.8-flash`, and 100 requests and 200K tokens a day
for Groq's `openai/gpt-oss-120b`, when this was written. A full run therefore needs a
paid key, or several days of `--limit` runs. Answers and judging can use different
providers or models (`JUDGE_PROVIDER`, `JUDGE_MODEL`), which gives each its own
allowance. Scores from different judge models are not comparable with each other. Short per-minute limits are waited out automatically; when
the daily cap is reached the run stops at once, saves what it has, and exits with
code 3 instead of reporting the missing scores as failures.

- **`retrieval_eval`** reports how often the right section is retrieved (hit rate),
  how high it ranks (MRR), and how often the refusal gate makes the right call.
- **`run_ragas`** runs every question through the full pipeline and scores
  faithfulness, answer relevancy, context precision and context recall with Ragas,
  using the judge model. It also reports refusal accuracy on final answers and
  citation validity. Details are written to `backend/evals/results/`.

Both exit non-zero when a metric is below `backend/evals/thresholds.json`, so they can gate a release.

Retrieval on the sample documents, measured 2026-12-25: hit rate 1.00, MRR 0.98,
refusal accuracy 1.00. The Ragas run has not been executed yet in this repository
because no Gemini key was available when it was written.

### Tuning the refusal threshold

The default of `-1.5` is the midpoint between the lowest-scoring answerable question
(2.48) and the highest-scoring unanswerable one (-5.59) on the sample documents.
Re-run `retrieval_eval` after adding your own documents and questions, and move the
threshold if the two groups sit elsewhere.

## Layout

```text
backend/
  app/
    config.py        settings
    models.py        shared data shapes
    ingest/          PDF reading, heading detection, sections and chunks
    index/           catalog, ChromaDB store, BM25 index, IndexService
    retrieval/       fusion, reranker, retriever
    generation/      model boundary, prompts, citation verifier, answerer
    pipeline.py      question → verified answer, as stage events
    api/main.py      FastAPI app
  evals/             dataset, retrieval eval, Ragas runner, thresholds
  tests/             pytest suite
  data/              sample PDFs
  Dockerfile
frontend/            Next.js app (chat page, documents page)
docker-compose.yml   runs both
```

## Known limits

- PDF only, and only PDFs with a text layer. Scanned PDFs are reported as failed.
- No login or per-document permissions: everyone who can reach the app can read
  every indexed document and manage the document list. Put it behind your network
  or an authenticating proxy.
- One API instance. ChromaDB runs embedded and the keyword index lives in process
  memory, so several replicas would not share an index.
- Section headings are detected from bold or larger type. PDFs without that signal
  fall back to a wording-based guess, which is less reliable.
- A document removed in the UI but still present in `backend/data/` returns on the next
  re-index. Deleting a PDF from disk removes it from the index on the next re-index.
- Indexing jobs are kept in memory and run one at a time. A restart forgets a job in
  progress; choose **Re-index all** afterwards.
- Uploading a file with the same name as an existing document replaces it.
