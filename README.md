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

## Project structure

```
backend/
  app/
    main.py              FastAPI app: /health, /api/llm/test
    config.py            settings from environment variables
    llm/
      gateway.py         ordered fallback + cooldown
      types.py           Message, LLMResult, error kinds
      providers/         gemini.py, openai_provider.py, anthropic_provider.py
    db/schema.sql        tables, pgvector + full-text indexes
  tests/test_gateway.py  fallback, cooldown and key-skipping tests
frontend/                Next.js dashboard and chat widget (next)
```

## Run the backend locally

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then add at least GEMINI_API_KEY
pytest                      # gateway tests, no API keys needed
uvicorn app.main:app --reload
```

- `GET http://localhost:8000/health` shows which providers are active (never the keys).
- `POST http://localhost:8000/api/llm/test` with `{"prompt": "Hello"}` checks your keys and the fallback order.
- API docs: `http://localhost:8000/docs`

Database: create a free Neon or Supabase Postgres, put its URL in `DATABASE_URL`, and run `backend/app/db/schema.sql`.

## Roadmap

- [x] Project structure, multi-provider LLM gateway with fallback and cooldown, database schema
- [ ] Document ingestion: upload, parse, OCR, chunk, embed
- [ ] Hybrid search + answers with citations (streaming)
- [ ] Human handoff tickets (tool calling)
- [ ] Next.js admin dashboard + embeddable chat widget
- [ ] Langfuse tracing on every answer
- [ ] Evaluation set (50+ questions) with accuracy, cost and latency report
- [ ] Deploy: Vercel + Render/Railway + Neon
