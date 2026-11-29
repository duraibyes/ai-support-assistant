"""Embeddings. One fixed model for the whole index (no provider fallback here: vectors
from different models are not comparable, so mixing them would break search)."""

import asyncio
import logging
from typing import Protocol

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.config import Settings

log = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    pass


class Embedder(Protocol):
    model: str
    dimensions: int

    async def embed_documents(self, items: list[tuple[str | None, str]]) -> list[list[float]]:
        """items: (document title, chunk text) pairs. Returns one vector per item."""
        ...

    async def embed_query(self, text: str) -> list[float]: ...


class GeminiEmbedder:
    """gemini-embedding-2. Documents and questions use different text prefixes
    (asymmetric retrieval), and each text is wrapped in its own Content: passing plain
    strings would return a single merged vector."""

    QUERY_TASK = "question answering"

    def __init__(
        self,
        api_key: str,
        model: str,
        dimensions: int,
        batch_size: int = 20,
        max_retries: int = 3,
        retry_base_seconds: float = 2.0,
    ):
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.retry_base_seconds = retry_base_seconds
        self._client = genai.Client(api_key=api_key)

    @staticmethod
    def document_text(title: str | None, text: str) -> str:
        return f"title: {title or 'none'} | text: {text}"

    @classmethod
    def query_text(cls, text: str) -> str:
        return f"task: {cls.QUERY_TASK} | query: {text}"

    async def embed_documents(self, items: list[tuple[str | None, str]]) -> list[list[float]]:
        texts = [self.document_text(title, text) for title, text in items]
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(await self._embed(texts[start : start + self.batch_size]))
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([self.query_text(text)]))[0]

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        contents = [types.Content(parts=[types.Part(text=t)]) for t in texts]
        config = types.EmbedContentConfig(output_dimensionality=self.dimensions)
        for attempt in range(self.max_retries + 1):
            try:
                result = await self._client.aio.models.embed_content(
                    model=self.model, contents=contents, config=config
                )
                break
            except genai_errors.APIError as e:
                retryable = e.code == 429 or (e.code or 0) >= 500
                if not retryable or attempt == self.max_retries:
                    raise EmbeddingError(f"Embedding failed: {e}") from e
                delay = self.retry_base_seconds * 2**attempt
                log.warning("Embedding call failed (%s), retrying in %.0fs", e.code, delay)
                await asyncio.sleep(delay)
            except Exception as e:
                raise EmbeddingError(f"Embedding failed: {type(e).__name__}: {e}") from e

        vectors = [list(e.values) for e in (result.embeddings or [])]
        if len(vectors) != len(texts):
            raise EmbeddingError(f"Expected {len(texts)} embeddings, got {len(vectors)}")
        if any(len(v) != self.dimensions for v in vectors):
            raise EmbeddingError(f"Expected {self.dimensions}-dimension vectors from {self.model}")
        return vectors


def build_embedder(settings: Settings) -> Embedder | None:
    """None when the embedding provider has no key (ingestion then reports a clear error)."""
    if settings.embedding_provider != "gemini":
        raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {settings.embedding_provider}")
    if not settings.gemini_api_key:
        return None
    return GeminiEmbedder(
        settings.gemini_api_key,
        settings.embedding_model,
        settings.embedding_dimensions,
        batch_size=settings.embedding_batch_size,
        max_retries=settings.embedding_max_retries,
    )
