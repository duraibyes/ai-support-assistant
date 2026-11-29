import pytest

from app.config import Settings
from app.llm.gateway import LLMGateway, build_providers
from app.llm.types import AllProvidersFailed, ErrorKind, LLMResult, Message, ProviderError

MSG = [Message(role="user", content="hi")]


class FakeProvider:
    def __init__(self, name, fail_with=None):
        self.name = name
        self.model = f"{name}-model"
        self.fail_with = fail_with
        self.calls = 0

    async def generate(self, system, messages, max_tokens):
        self.calls += 1
        if self.fail_with:
            raise ProviderError(self.name, self.fail_with, "boom")
        return LLMResult(text=f"answer from {self.name}", provider=self.name, model=self.model)


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


async def test_first_provider_answers():
    a, b = FakeProvider("gemini"), FakeProvider("openai")
    result = await LLMGateway([a, b]).generate(MSG)
    assert result.provider == "gemini" and result.fallbacks == []
    assert b.calls == 0


async def test_falls_back_on_rate_limit_and_records_it():
    a, b = FakeProvider("gemini", ErrorKind.RATE_LIMIT), FakeProvider("openai")
    result = await LLMGateway([a, b]).generate(MSG)
    assert result.provider == "openai"
    assert result.fallbacks == ["gemini"]


async def test_cooling_provider_is_not_called_again():
    clock = FakeClock()
    a, b = FakeProvider("gemini", ErrorKind.RATE_LIMIT), FakeProvider("openai")
    gw = LLMGateway([a, b], cooldown_seconds=300, clock=clock)
    await gw.generate(MSG)
    await gw.generate(MSG)
    assert a.calls == 1  # skipped on the second request
    clock.now += 301
    a.fail_with = None
    result = await gw.generate(MSG)
    assert result.provider == "gemini" and a.calls == 2


async def test_auth_error_cools_down_longer():
    clock = FakeClock()
    a, b = FakeProvider("gemini", ErrorKind.AUTH), FakeProvider("openai")
    gw = LLMGateway([a, b], cooldown_seconds=300, auth_cooldown_seconds=3600, clock=clock)
    await gw.generate(MSG)
    clock.now += 301
    assert gw.is_cooling("gemini")
    clock.now += 3300
    assert not gw.is_cooling("gemini")


async def test_bad_request_does_not_fall_back():
    a, b = FakeProvider("gemini", ErrorKind.BAD_REQUEST), FakeProvider("openai")
    with pytest.raises(ProviderError):
        await LLMGateway([a, b]).generate(MSG)
    assert b.calls == 0


async def test_all_failed_raises_with_details():
    a, b = FakeProvider("gemini", ErrorKind.UNAVAILABLE), FakeProvider("openai", ErrorKind.RATE_LIMIT)
    with pytest.raises(AllProvidersFailed) as info:
        await LLMGateway([a, b]).generate(MSG)
    assert [e.provider for e in info.value.errors] == ["gemini", "openai"]


def test_providers_without_keys_are_never_built():
    settings = Settings(_env_file=None, llm_provider_order="gemini,openai,anthropic",
                        gemini_api_key="g-key", openai_api_key="  ", anthropic_api_key=None)
    assert [p.name for p in build_providers(settings)] == ["gemini"]


def test_order_follows_env():
    settings = Settings(_env_file=None, llm_provider_order="anthropic, gemini",
                        gemini_api_key="g", openai_api_key="o", anthropic_api_key="a")
    assert [p.name for p in build_providers(settings)] == ["anthropic", "gemini"]


def test_unknown_provider_rejected():
    with pytest.raises(ValueError):
        Settings(_env_file=None, llm_provider_order="gemini,llama").provider_order
