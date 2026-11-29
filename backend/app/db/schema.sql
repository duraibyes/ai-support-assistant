-- AI Support Assistant: PostgreSQL schema (needs the pgvector extension, available on Neon and Supabase).
-- Every business table carries org_id so each company's data stays separate (multi-tenancy).

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE organizations (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name        text NOT NULL,
    widget_key  text NOT NULL UNIQUE,          -- public key used by the website chat widget
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE users (
    id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    org_id        uuid NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    email         text NOT NULL UNIQUE,
    password_hash text NOT NULL,
    role          text NOT NULL CHECK (role IN ('admin', 'agent')),
    created_at    timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE documents (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    org_id      uuid NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    title       text NOT NULL,
    source_type text NOT NULL CHECK (source_type IN ('pdf', 'text', 'url', 'faq')),
    source_ref  text,                          -- file name or URL
    status      text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'processing', 'ready', 'failed')),
    error       text,
    created_at  timestamptz NOT NULL DEFAULT now()
);

-- One row per chunk of a document. The vector size must match EMBEDDING_DIMENSIONS (768).
CREATE TABLE chunks (
    id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    org_id       uuid NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    document_id  uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index  int  NOT NULL,
    content      text NOT NULL,
    page         int,
    embedding    vector(768) NOT NULL,
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    created_at   timestamptz NOT NULL DEFAULT now(),
    UNIQUE (document_id, chunk_index)
);
CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);  -- vector search
CREATE INDEX chunks_tsv_gin ON chunks USING gin (tsv);                                   -- keyword search
CREATE INDEX chunks_org ON chunks (org_id);

CREATE TABLE conversations (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    org_id      uuid NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    visitor_id  text,                          -- anonymous id from the widget
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE messages (
    id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    org_id           uuid NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    conversation_id  uuid NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role             text NOT NULL CHECK (role IN ('user', 'assistant')),
    content          text NOT NULL,
    citations        jsonb NOT NULL DEFAULT '[]',   -- [{chunk_id, document_title, page}]
    provider         text,                          -- which LLM answered
    model            text,
    input_tokens     int,
    output_tokens    int,
    latency_ms       int,
    created_at       timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX messages_conversation ON messages (conversation_id, created_at);

-- Questions the assistant could not answer, handed to a human agent.
CREATE TABLE tickets (
    id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    org_id           uuid NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    conversation_id  uuid REFERENCES conversations(id) ON DELETE SET NULL,
    question         text NOT NULL,
    customer_email   text,
    status           text NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'in_progress', 'resolved')),
    assigned_to      uuid REFERENCES users(id) ON DELETE SET NULL,
    created_at       timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX tickets_org_status ON tickets (org_id, status);

-- Results of accuracy test runs (evals).
CREATE TABLE eval_runs (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    org_id          uuid NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
    question_count  int NOT NULL,
    accuracy        numeric(5, 2),
    retrieval_hit_rate numeric(5, 2),
    avg_latency_ms  int,
    total_cost_usd  numeric(10, 4),
    notes           text,
    created_at      timestamptz NOT NULL DEFAULT now()
);
