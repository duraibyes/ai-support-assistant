"""Anthropic Claude provider (Messages API). Note: a Claude.ai subscription does not
include API access; the key comes from the Claude Console, billed separately."""

import anthropic

from app.llm.types import ErrorKind, LLMResult, Message, ProviderError


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str, model: str, timeout_seconds: float):
        self.model = model
        self._client = anthropic.AsyncAnthropic(api_key=api_key, timeout=timeout_seconds, max_retries=0)

    async def generate(self, system: str | None, messages: list[Message], max_tokens: int) -> LLMResult:
        kwargs = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }
        if system:
            kwargs["system"] = system
        try:
            response = await self._client.messages.create(**kwargs)
        except anthropic.RateLimitError as e:
            raise ProviderError(self.name, ErrorKind.RATE_LIMIT, str(e)) from e
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            raise ProviderError(self.name, ErrorKind.AUTH, str(e)) from e
        except (anthropic.APIConnectionError, anthropic.InternalServerError) as e:
            raise ProviderError(self.name, ErrorKind.UNAVAILABLE, str(e)) from e
        except anthropic.APIStatusError as e:
            if "credit balance" in str(e).lower():  # out of credit is reported as a 400
                kind = ErrorKind.AUTH
            elif e.status_code >= 500:  # includes 529 overloaded
                kind = ErrorKind.UNAVAILABLE
            else:
                kind = ErrorKind.BAD_REQUEST
            raise ProviderError(self.name, kind, str(e)) from e

        text = "".join(block.text for block in response.content if block.type == "text")
        return LLMResult(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
