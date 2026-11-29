"""OpenAI provider (Chat Completions)."""

import openai

from app.llm.types import ErrorKind, LLMResult, Message, ProviderError


class OpenAIProvider:
    name = "openai"

    def __init__(self, api_key: str, model: str, timeout_seconds: float):
        self.model = model
        # No SDK retries: on a 429 we want to fall back to the next provider immediately.
        self._client = openai.AsyncOpenAI(api_key=api_key, timeout=timeout_seconds, max_retries=0)

    async def generate(self, system: str | None, messages: list[Message], max_tokens: int) -> LLMResult:
        payload = [{"role": "system", "content": system}] if system else []
        payload += [{"role": m.role, "content": m.content} for m in messages]
        try:
            response = await self._client.chat.completions.create(
                model=self.model, messages=payload, max_completion_tokens=max_tokens
            )
        except openai.RateLimitError as e:  # includes insufficient_quota on unfunded accounts
            raise ProviderError(self.name, ErrorKind.RATE_LIMIT, str(e)) from e
        except (openai.AuthenticationError, openai.PermissionDeniedError) as e:
            raise ProviderError(self.name, ErrorKind.AUTH, str(e)) from e
        except (openai.APIConnectionError, openai.InternalServerError) as e:
            raise ProviderError(self.name, ErrorKind.UNAVAILABLE, str(e)) from e
        except openai.APIStatusError as e:
            kind = ErrorKind.UNAVAILABLE if e.status_code >= 500 else ErrorKind.BAD_REQUEST
            raise ProviderError(self.name, kind, str(e)) from e

        usage = response.usage
        return LLMResult(
            text=response.choices[0].message.content or "",
            provider=self.name,
            model=self.model,
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
        )
