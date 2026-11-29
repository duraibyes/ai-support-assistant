"""Test doubles."""

import hashlib
import math
import re


class FakeEmbedder:
    """Deterministic bag-of-words vectors: texts that share words get similar vectors,
    so vector search behaves sensibly in tests without calling an API."""

    model = "fake-embedding"

    def __init__(self, dimensions: int = 768):
        self.dimensions = dimensions
        self.document_calls = 0

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimensions
            vec[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    async def embed_documents(self, items):
        self.document_calls += 1
        return [self._vector(text) for _, text in items]

    async def embed_query(self, text):
        return self._vector(text)
