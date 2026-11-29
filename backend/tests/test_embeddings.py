from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors

from app.embeddings import EmbeddingError, GeminiEmbedder


def make_embedder(responses, batch_size=2, max_retries=2):
    emb = GeminiEmbedder("fake-key", "gemini-embedding-2", 4, batch_size=batch_size,
                         max_retries=max_retries, retry_base_seconds=0)
    calls = []

    async def embed_content(model, contents, config):
        calls.append([c.parts[0].text for c in contents])
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if response == "ok":
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.5] * 4) for _ in contents])
        return response

    emb._client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(embed_content=embed_content)))
    return emb, calls


def api_error(code):
    return genai_errors.APIError(code, {"error": {"code": code, "message": "x", "status": "X"}})


async def test_each_text_wrapped_with_document_prefix_and_batched():
    emb, calls = make_embedder(["ok", "ok"])
    vectors = await emb.embed_documents([("Policy", "a"), (None, "b"), ("Policy", "c")])
    assert len(vectors) == 3
    assert calls == [
        ["title: Policy | text: a", "title: none | text: b"],
        ["title: Policy | text: c"],
    ]


async def test_query_uses_question_answering_prefix():
    emb, calls = make_embedder(["ok"])
    await emb.embed_query("How do refunds work?")
    assert calls == [["task: question answering | query: How do refunds work?"]]


async def test_retries_on_rate_limit_then_succeeds():
    emb, calls = make_embedder([api_error(429), "ok"])
    assert len(await emb.embed_documents([(None, "a")])) == 1
    assert len(calls) == 2


async def test_does_not_retry_bad_request():
    emb, calls = make_embedder([api_error(400), "ok"])
    with pytest.raises(EmbeddingError):
        await emb.embed_documents([(None, "a")])
    assert len(calls) == 1


async def test_wrong_vector_count_is_an_error():
    single = SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1] * 4)])
    emb, _ = make_embedder([single])
    with pytest.raises(EmbeddingError):
        await emb.embed_documents([(None, "a"), (None, "b")])
