# AI Support Assistant

A multi-tenant AI customer-support SaaS. A business uploads its documents (PDFs, FAQs, web pages) and adds a chat widget to its website. Customers ask questions; the assistant answers **only from those documents, with citations**, and hands anything it can't answer to a human as a support ticket.

Built as a production-style RAG system: measured accuracy, cost and latency tracking, multi-provider LLM fallback, and per-company data isolation.

## How it works

**1. Add documents (company side)**
Upload → parse text (PDF, OCR for scans) → split into chunks → embed → store in Postgres with pgvector.

**2. Answer a question (customer side)**
Question → hybrid search (vector + keyword) → LLM answers from the retrieved chunks with citations → reply, or create a ticket for a human when the answer isn't in the documents.

**3. Measure everything**
Every answer is traced in Langfuse (prompt, retrieved chunks, provider, tokens, cost, latency). An evaluation set of 50+ questions measures accuracy after every change.

## Stack

| Layer | Choice |
| --- | --- |
| Frontend | Next.js, TypeScript, Tailwind CSS (admin dashboard + embeddable chat widget) |
| Backend | Python, FastAPI |
| Database | PostgreSQL + pgvector (app data and vectors in one database) |
| LLMs | Gemini, OpenAI, Claude behind one gateway with ordered fallback |
| Embeddings | Gemini embeddings, 768 dimensions |
| Observability | Langfuse |
| Evals | LLM-as-judge + retrieval hit rate |
| Deploy | Vercel (frontend), Render or Railway (backend), Neon or Supabase (database) |

## LLM gateway: free tiers first, paid last

`backend/app/llm/gateway.py` tries providers in the order set by `LLM_PROVIDER_ORDER` (default `gemini,openai,anthropic`).

- **No key, no call.** A provider whose API key is empty is never constructed or called.
- **Falls back only when it should.** Quota, rate-limit, outage, timeout, invalid-key and out-of-credit errors move to the next provider. A malformed request does not, because every provider would reject it.
- **Cooldown.** A provider that hit its quota is skipped for `LLM_COOLDOWN_SECONDS` (default 5 min); an invalid key or empty balance for `LLM_AUTH_COOLDOWN_SECONDS` (default 1 h). No wasted calls on every request.
- **Traceable.** Each answer records which provider answered and which ones failed first.

Embeddings deliberately do **not** fall back: vectors from different models can't share an index.

## Document ingestion

Upload a PDF, text or Markdown file, or paste text/FAQ content. The API returns immediately with `status: pending`; processing runs in the background:

1. **Parse** (`app/ingest/parse.py`): text per page, so answers can cite the page. Blank pages are skipped; scanned pages use OCR when Tesseract is installed (optional).
2. **Chunk** (`app/ingest/chunk.py`): ~1,200-character chunks with ~200 characters of overlap, split on paragraphs, then sentences, then words. Chunks never cross a page.
3. **Embed** (`app/embeddings.py`): `gemini-embedding-2` at 768 dimensions, in batches of 20, retrying on rate limits. Documents and questions get different prefixes (`title: … | text: …` vs `task: question answering | query: …`), as the model expects for retrieval.
4. **Store**: chunks and vectors are written in one transaction, then the document becomes `ready` (or `failed` with the error message).

Every query is scoped by `org_id`; tests check that one company can't read or delete another's documents.

## API

| Method | Path | What it does |
| --- | --- | --- |
| GET | `/health` | Database, embedding model and LLM providers status (never keys) |
| POST | `/api/llm/test` | Check keys and fallback: `{"prompt": "Hello"}` |
| POST | `/api/orgs` | Create a company: `{"name": "Acme"}` → returns its `id` |
| POST | `/api/documents` | Upload a file (multipart `file`, optional `title`) |
| POST | `/api/documents/text` | Paste content: `{"title", "content", "source_type": "text" \| "faq"}` |
| GET | `/api/documents` | List documents with status and chunk count |
| GET | `/api/documents/{id}` | One document's status |
| DELETE | `/api/documents/{id}` | Delete a document and its chunks |

Document endpoints take the company in an `X-Org-Id` header for now. This is temporary: it is replaced by login-based auth when the admin dashboard is built.

## Project structure

```
backend/
  app/
    main.py              FastAPI app and startup wiring
    config.py            settings from environment variables
    embeddings.py        Gemini embeddings: prefixes, batching, retries
    api/                 orgs.py, documents.py, deps.py
    ingest/              parse.py, chunk.py, service.py
    llm/
      gateway.py         ordered fallback + cooldown
      types.py           Message, LLMResult, error kinds
      providers/         gemini.py, openai_provider.py, anthropic_provider.py
    db/
      schema.sql         tables, pgvector + full-text indexes
      pool.py, migrate.py
  tests/                 gateway, parsing, chunking, embeddings, database integration
frontend/                Next.js dashboard and chat widget (next)
```

## Run the backend locally

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add GEMINI_API_KEY and DATABASE_URL
python -m app.db.migrate    # create tables (safe to re-run)
uvicorn app.main:app --reload
```

Database: create a free Postgres on [Neon](https://neon.tech) or Supabase (both include pgvector) and put its connection string in `DATABASE_URL`.

Open `http://localhost:8000/docs` to try every endpoint in the browser, or:

```bash
curl -X POST localhost:8000/api/orgs -H "Content-Type: application/json" -d '{"name":"Demo Store"}'
# copy the "id" from the response
curl -X POST localhost:8000/api/documents -H "X-Org-Id: <id>" -F "file=@policy.pdf"
curl localhost:8000/api/documents -H "X-Org-Id: <id>"     # status: pending -> ready
```

### Tests

```bash
pytest                                   # unit tests, no keys or database needed
TEST_DATABASE_URL=postgresql://... pytest  # also runs the database integration tests
```

Use a throwaway database for `TEST_DATABASE_URL`: the integration tests reset its schema.

## Roadmap

- [x] Project structure, multi-provider LLM gateway with fallback and cooldown, database schema
- [x] Document ingestion: upload, parse, optional OCR, chunk, embed, store; status tracking; tenant isolation
- [ ] Move background processing to a job queue for large uploads
- [ ] Hybrid search + answers with citations (streaming)
- [ ] Human handoff tickets (tool calling)
- [ ] Next.js admin dashboard + embeddable chat widget
- [ ] Langfuse tracing on every answer
- [ ] Evaluation set (50+ questions) with accuracy, cost and latency report
- [ ] Deploy: Vercel + Render/Railway + Neon
