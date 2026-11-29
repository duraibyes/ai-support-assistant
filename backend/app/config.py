"""Application settings, read from environment variables (or backend/.env)."""

from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

KNOWN_PROVIDERS = ("gemini", "openai", "anthropic")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Order in which LLM providers are tried. Providers without an API key are skipped
    # entirely: they are never constructed and never called.
    llm_provider_order: str = "gemini,openai,anthropic"

    gemini_api_key: str | None = None
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None

    gemini_model: str = "gemini-3.8-flash"
    openai_model: str = "gpt-5.4-mini"
    anthropic_model: str = "claude-haiku-5-5"

    # After a quota, rate-limit or outage error, skip that provider for this long.
    llm_cooldown_seconds: int = 300
    # After an invalid-key or out-of-credit error, skip it for longer.
    llm_auth_cooldown_seconds: int = 3600
    llm_timeout_seconds: float = 30.0
    llm_max_output_tokens: int = 1024

    # Embeddings never fall back between providers: vectors from different models
    # cannot be mixed in one index. Changing these means re-indexing all documents.
    embedding_provider: str = "gemini"
    embedding_model: str = "gemini-embedding-2"
    embedding_dimensions: int = 768
    embedding_batch_size: int = 20
    embedding_max_retries: int = 3

    # Ingestion
    max_upload_mb: int = 15
    chunk_max_chars: int = 1200
    chunk_overlap_chars: int = 200

    database_url: str | None = None

    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    cors_origins: str = "http://localhost:3000"

    @field_validator(
        "gemini_api_key",
        "openai_api_key",
        "anthropic_api_key",
        "database_url",
        "langfuse_public_key",
        "langfuse_secret_key",
        mode="before",
    )
    @classmethod
    def blank_is_none(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = str(value).strip()
        return value or None

    @property
    def provider_order(self) -> list[str]:
        names = [n.strip().lower() for n in self.llm_provider_order.split(",") if n.strip()]
        unknown = [n for n in names if n not in KNOWN_PROVIDERS]
        if unknown:
            raise ValueError(f"Unknown LLM provider(s) in LLM_PROVIDER_ORDER: {unknown}")
        # Drop duplicates, keep first position.
        return list(dict.fromkeys(names))

    def api_key_for(self, provider: str) -> str | None:
        return {
            "gemini": self.gemini_api_key,
            "openai": self.openai_api_key,
            "anthropic": self.anthropic_api_key,
        }[provider]

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
