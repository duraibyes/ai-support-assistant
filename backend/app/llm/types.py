"""Shared types for the LLM layer."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, Protocol


@dataclass(frozen=True)
class Message:
    role: Literal["user", "assistant"]
    content: str


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    # Providers that were tried and failed before this one answered.
    fallbacks: list[str] = field(default_factory=list)


class ErrorKind(Enum):
    RATE_LIMIT = "rate_limit"  # 429, quota exhausted -> fall back, short cooldown
    AUTH = "auth"  # bad key, no credit -> fall back, long cooldown
    UNAVAILABLE = "unavailable"  # 5xx, overloaded, timeout, network -> fall back, short cooldown
    BAD_REQUEST = "bad_request"  # our request is wrong -> do NOT fall back, raise


class ProviderError(Exception):
    def __init__(self, provider: str, kind: ErrorKind, message: str):
        super().__init__(f"[{provider}] {kind.value}: {message}")
        self.provider = provider
        self.kind = kind
        self.message = message


class AllProvidersFailed(Exception):
    def __init__(self, errors: list[ProviderError], skipped: list[str]):
        self.errors = errors
        self.skipped = skipped
        detail = "; ".join(str(e) for e in errors) or "no provider was available"
        if skipped:
            detail += f" (cooling down: {', '.join(skipped)})"
        super().__init__(f"All LLM providers failed: {detail}")


class LLMProvider(Protocol):
    name: str
    model: str

    async def generate(
        self, system: str | None, messages: list[Message], max_tokens: int
    ) -> LLMResult: ...
