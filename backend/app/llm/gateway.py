"""LLM gateway: tries providers in order, falls back on quota/outage errors, and cools
failed providers down so we don't waste a call on them for every request."""

import logging
import time
from collections.abc import Callable

from app.config import Settings
from app.llm.types import (
    AllProvidersFailed,
    ErrorKind,
    LLMProvider,
    LLMResult,
    Message,
    ProviderError,
)

log = logging.getLogger(__name__)


class LLMGateway:
    def __init__(
        self,
        providers: list[LLMProvider],
        cooldown_seconds: float = 300,
        auth_cooldown_seconds: float = 3600,
        max_tokens: int = 1024,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.providers = providers
        self.cooldown_seconds = cooldown_seconds
        self.auth_cooldown_seconds = auth_cooldown_seconds
        self.max_tokens = max_tokens
        self._clock = clock
        self._cooling_until: dict[str, float] = {}

    def is_cooling(self, name: str) -> bool:
        until = self._cooling_until.get(name)
        if until is None:
            return False
        if self._clock() >= until:
            del self._cooling_until[name]
            return False
        return True

    def status(self) -> list[dict]:
        """Provider names, models and whether they are cooling down. Never includes keys."""
        return [
            {"provider": p.name, "model": p.model, "cooling_down": self.is_cooling(p.name)}
            for p in self.providers
        ]

    def _cool_down(self, error: ProviderError) -> None:
        seconds = self.auth_cooldown_seconds if error.kind is ErrorKind.AUTH else self.cooldown_seconds
        self._cooling_until[error.provider] = self._clock() + seconds
        log.warning("LLM provider %s cooling down for %ss: %s", error.provider, seconds, error.message)

    async def generate(
        self, messages: list[Message], system: str | None = None, max_tokens: int | None = None
    ) -> LLMResult:
        errors: list[ProviderError] = []
        skipped: list[str] = []
        for provider in self.providers:
            if self.is_cooling(provider.name):
                skipped.append(provider.name)
                continue
            try:
                result = await provider.generate(system, messages, max_tokens or self.max_tokens)
            except ProviderError as error:
                if error.kind is ErrorKind.BAD_REQUEST:
                    # Another provider would reject the same request; surface it.
                    raise
                self._cool_down(error)
                errors.append(error)
                continue
            result.fallbacks = [e.provider for e in errors]
            return result
        raise AllProvidersFailed(errors, skipped)


def build_providers(settings: Settings) -> list[LLMProvider]:
    """Create clients only for providers that have an API key, in the configured order.
    SDKs are imported lazily, so a provider with no key costs nothing."""
    providers: list[LLMProvider] = []
    for name in settings.provider_order:
        key = settings.api_key_for(name)
        if not key:
            log.info("LLM provider %s skipped: no API key set", name)
            continue
        if name == "gemini":
            from app.llm.providers.gemini import GeminiProvider

            providers.append(GeminiProvider(key, settings.gemini_model, settings.llm_timeout_seconds))
        elif name == "openai":
            from app.llm.providers.openai_provider import OpenAIProvider

            providers.append(OpenAIProvider(key, settings.openai_model, settings.llm_timeout_seconds))
        elif name == "anthropic":
            from app.llm.providers.anthropic_provider import AnthropicProvider

            providers.append(
                AnthropicProvider(key, settings.anthropic_model, settings.llm_timeout_seconds)
            )
    return providers


def build_gateway(settings: Settings) -> LLMGateway:
    return LLMGateway(
        build_providers(settings),
        cooldown_seconds=settings.llm_cooldown_seconds,
        auth_cooldown_seconds=settings.llm_auth_cooldown_seconds,
        max_tokens=settings.llm_max_output_tokens,
    )
