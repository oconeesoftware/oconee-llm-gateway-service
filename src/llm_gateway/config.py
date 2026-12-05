"""Application configuration, loaded from the environment.

Settings are typed with Pydantic so a misconfigured deployment fails fast at
startup with a readable error instead of misbehaving at request time.
"""

from functools import lru_cache
from typing import Annotated, Literal

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LLM_GATEWAY_",
        env_file=".env",
        extra="ignore",
    )

    app_name: str = "llm-gateway-service"
    app_version: str = "0.2.0"
    environment: Literal["local", "test", "production"] = "local"

    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None

    default_provider: Literal["openai", "anthropic", "fake"] = "openai"
    default_openai_model: str = "gpt-4o-mini"
    default_anthropic_model: str = "claude-3-5-haiku-latest"
    default_fake_model: str = "fake-1"

    request_timeout_seconds: float = 30.0
    enable_fake_provider: bool = True

    # Client authentication and rate limiting (Step 4). Keys are supplied as
    # a comma-separated list (LLM_GATEWAY_API_KEYS="key-one,key-two") and are
    # hashed at startup — only the hashes are kept. An empty list disables
    # auth entirely, the same way a missing provider key disables a provider.
    # NoDecode stops pydantic-settings from JSON-decoding the env value so
    # the validator below can split the comma-separated form.
    api_keys: Annotated[list[SecretStr], NoDecode] = []

    rate_limit_requests: int = 60
    rate_limit_window_seconds: float = 60.0

    @field_validator("api_keys", mode="before")
    @classmethod
    def _split_api_keys(cls, value: object) -> object:
        """Accept the comma-separated env form as well as a real list."""
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings, built once."""
    return Settings()
