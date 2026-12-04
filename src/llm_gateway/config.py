"""Application configuration, loaded from the environment.

Settings are typed with Pydantic so a misconfigured deployment fails fast at
startup with a readable error instead of misbehaving at request time.
"""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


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


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings, built once."""
    return Settings()
