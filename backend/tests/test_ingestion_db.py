"""Integration tests against a real Postgres with pgvector.
Run with: TEST_DATABASE_URL=postgresql://... pytest (skipped when it isn't set)."""

import asyncio
import os

import numpy as np
import psycopg
import pytest
from fastapi.testclient import TestClient
from pgvector.psycopg import register_vector

from app.config import get_settings
from app.db.pool import apply_schema
from tests.fakes import FakeEmbedder
from tests.test_parse_chunk import make_pdf

TEST_DB = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not TEST_DB, reason="TEST_DATABASE_URL not set")

FAQ = """Refund policy
You can get a full refund within 30 days of purchase. Refunds go back to the original payment method.

Shipping
Orders ship within 2 business days. Delivery inside India takes 3 to 5 days.

Support hours
Our support team is available Monday to Saturday, 9 AM to 7 PM IST."""


@pytest.fixture()
def client(monkeypatch):
    with psycopg.connect(TEST_DB, autocommit=True) as conn:
        conn.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public;")
    asyncio.run(apply_schema(TEST_DB))
    monkeypatch.setenv("DATABASE_URL", TEST_DB)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    get_settings.cache_clear()
    from app.main import app

    with TestClient(app) as c:
        app.state.ingestion.embedder = FakeEmbedder()
        yield c
    get_settings.cache_clear()


def new_org(client, name="Acme"):
    r = client.post("/api/orgs", json={"name": name})
    assert r.status_code == 201
    return {"X-Org-Id": r.json()["id"]}


def nearest_chunk(org_id, question):
    vec = np.asarray(FakeEmbedder()._vector(question), dtype=np.float32)
    with psycopg.connect(TEST_DB) as conn:
        register_vector(conn)
        return conn.execute(
            "SELECT content FROM chunks WHERE org_id = %s ORDER BY embedding <=> %s LIMIT 1",
            (org_id, vec),
        ).fetchone()[0]


def test_text_document_is_chunked_embedded_and_searchable(client):
    headers = new_org(client)
    r = client.post("/api/documents/text", headers=headers,
                    json={"title": "Store FAQ", "content": FAQ, "source_type": "faq"})
    assert r.status_code == 202
    doc_id = r.json()["id"]

    doc = client.get(f"/api/documents/{doc_id}", headers=headers).json()
    assert doc["status"] == "ready", doc
    assert doc["chunk_count"] >= 1 and doc["error"] is None

    best = nearest_chunk(headers["X-Org-Id"], "how many days for a refund")
    assert "refund" in best.lower()


def test_pdf_upload_keeps_page_numbers(client):
    headers = new_org(client)
    pdf = make_pdf(["Warranty covers 1 year of repairs.", "Returns need the original box."])
    r = client.post("/api/documents", headers=headers,
                    files={"file": ("warranty.pdf", pdf, "application/pdf")})
    assert r.status_code == 202
    doc = client.get(f"/api/documents/{r.json()['id']}", headers=headers).json()
    assert doc["status"] == "ready" and doc["page_count"] == 2 and doc["title"] == "warranty"

    with psycopg.connect(TEST_DB) as conn:
        pages = [row[0] for row in conn.execute(
            "SELECT page FROM chunks WHERE document_id = %s ORDER BY chunk_index", (doc["id"],))]
    assert pages == [1, 2]


def test_failed_document_records_the_error(client):
    headers = new_org(client)
    r = client.post("/api/documents", headers=headers,
                    files={"file": ("scan.pdf", make_pdf([None]), "application/pdf")})
    doc = client.get(f"/api/documents/{r.json()['id']}", headers=headers).json()
    assert doc["status"] == "failed" and "No text found" in doc["error"]


def test_rejects_unsupported_and_oversized_files(client, monkeypatch):
    headers = new_org(client)
    r = client.post("/api/documents", headers=headers, files={"file": ("a.xlsx", b"x", "application/octet-stream")})
    assert r.status_code == 415
    monkeypatch.setattr(get_settings(), "max_upload_mb", 0)
    r = client.post("/api/documents", headers=headers, files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 413


def test_organizations_cannot_see_each_others_documents(client):
    acme, other = new_org(client, "Acme"), new_org(client, "Other")
    doc_id = client.post("/api/documents/text", headers=acme,
                         json={"title": "Secret", "content": "Acme internal pricing"}).json()["id"]
    assert client.get(f"/api/documents/{doc_id}", headers=other).status_code == 404
    assert client.delete(f"/api/documents/{doc_id}", headers=other).status_code == 404
    assert client.get("/api/documents", headers=other).json() == []
    assert len(client.get("/api/documents", headers=acme).json()) == 1


def test_delete_removes_chunks(client):
    headers = new_org(client)
    doc_id = client.post("/api/documents/text", headers=headers,
                         json={"title": "FAQ", "content": FAQ}).json()["id"]
    assert client.delete(f"/api/documents/{doc_id}", headers=headers).status_code == 204
    with psycopg.connect(TEST_DB) as conn:
        assert conn.execute("SELECT count(*) FROM chunks WHERE document_id = %s", (doc_id,)).fetchone()[0] == 0


def test_unknown_org_is_rejected(client):
    r = client.get("/api/documents", headers={"X-Org-Id": "00000000-0000-0000-0000-000000000000"})
    assert r.status_code == 404


def test_missing_embedding_key_fails_clearly(client):
    from app.main import app

    app.state.ingestion.embedder = None
    headers = new_org(client)
    doc_id = client.post("/api/documents/text", headers=headers,
                         json={"title": "FAQ", "content": FAQ}).json()["id"]
    doc = client.get(f"/api/documents/{doc_id}", headers=headers).json()
    assert doc["status"] == "failed" and "GEMINI_API_KEY" in doc["error"]
