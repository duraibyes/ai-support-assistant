"""Google Gemini provider (google-genai SDK)."""

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.llm.types import ErrorKind, LLMResult, Message, ProviderError


class GeminiProvider:
    name = "gemini"

    def __init__(self, api_key: str, model: str, timeout_seconds: float):
        self.model = model
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000)),
        )

    async def generate(self, system: str | None, messages: list[Message], max_tokens: int) -> LLMResult:
        contents = [
            types.Content(role="model" if m.role == "assistant" else "user", parts=[types.Part(text=m.content)])
            for m in messages
        ]
        config = types.GenerateContentConfig(system_instruction=system, max_output_tokens=max_tokens)
        try:
            response = await self._client.aio.models.generate_content(
                model=self.model, contents=contents, config=config
            )
        except genai_errors.APIError as e:
            raise ProviderError(self.name, _classify(e.code, str(e)), str(e)) from e
        except Exception as e:
            # Network, proxy and timeout errors surface from the SDK's own HTTP stack,
            # whose exception classes vary by SDK version; treat them all as an outage.
            raise ProviderError(self.name, ErrorKind.UNAVAILABLE, f"{type(e).__name__}: {e}") from e

        usage = response.usage_metadata
        return LLMResult(
            text=response.text or "",
            provider=self.name,
            model=self.model,
            input_tokens=getattr(usage, "prompt_token_count", None),
            output_tokens=getattr(usage, "candidates_token_count", None),
        )


def _classify(code: int | None, message: str) -> ErrorKind:
    lowered = message.lower()
    if code == 429 or "resource_exhausted" in lowered or "quota" in lowered:
        return ErrorKind.RATE_LIMIT
    # Gemini reports an invalid key as 400 INVALID_ARGUMENT.
    if code in (401, 403) or "api key not valid" in lowered or "api_key_invalid" in lowered:
        return ErrorKind.AUTH
    if code is None or code >= 500:
        return ErrorKind.UNAVAILABLE
    return ErrorKind.BAD_REQUEST
