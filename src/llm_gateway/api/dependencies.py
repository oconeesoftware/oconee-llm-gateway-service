"""FastAPI dependencies: how the app builds and shares its services.

The gateway is constructed once from settings (a provider is only included
when its API key is configured) and injected into routes with Depends, which
is what lets tests substitute a gateway backed by the fake provider. The
same module builds the Step 4 security pieces — the API-key authenticator
and the rate limiter — and the guard dependency the chat routes use.
"""

import math
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, Header, HTTPException

from llm_gateway.config import Settings, get_settings
from llm_gateway.providers import AnthropicProvider, FakeProvider, LLMProvider, OpenAIProvider
from llm_gateway.schemas import ProviderName
from llm_gateway.security import ApiKeyAuthenticator, FixedWindowRateLimiter, hash_api_key
from llm_gateway.services import GatewayService


def build_gateway(settings: Settings) -> GatewayService:
    providers: dict[ProviderName, LLMProvider] = {}
    if settings.openai_api_key is not None:
        providers["openai"] = OpenAIProvider(
            api_key=settings.openai_api_key.get_secret_value(),
            timeout=settings.request_timeout_seconds,
        )
    if settings.anthropic_api_key is not None:
        providers["anthropic"] = AnthropicProvider(
            api_key=settings.anthropic_api_key.get_secret_value(),
            timeout=settings.request_timeout_seconds,
        )
    if settings.enable_fake_provider:
        providers["fake"] = FakeProvider()

    default_models: dict[ProviderName, str] = {
        "openai": settings.default_openai_model,
        "anthropic": settings.default_anthropic_model,
        "fake": settings.default_fake_model,
    }
    default = settings.default_provider
    if default not in providers:
        default = next(iter(providers))
    return GatewayService(
        providers=providers,
        default_provider=default,
        default_models=default_models,
    )


@lru_cache
def get_gateway() -> GatewayService:
    return build_gateway(get_settings())


def build_authenticator(settings: Settings) -> ApiKeyAuthenticator:
    """Hash every configured key once; the raw keys are not retained."""
    key_hashes = {
        f"key-{index}": hash_api_key(secret.get_secret_value())
        for index, secret in enumerate(settings.api_keys, start=1)
    }
    return ApiKeyAuthenticator(key_hashes)


@lru_cache
def get_authenticator() -> ApiKeyAuthenticator:
    return build_authenticator(get_settings())


def build_rate_limiter(settings: Settings) -> FixedWindowRateLimiter:
    return FixedWindowRateLimiter(
        max_requests=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window_seconds,
    )


@lru_cache
def get_rate_limiter() -> FixedWindowRateLimiter:
    return build_rate_limiter(get_settings())


async def require_client(
    authenticator: Annotated[ApiKeyAuthenticator, Depends(get_authenticator)],
    rate_limiter: Annotated[FixedWindowRateLimiter, Depends(get_rate_limiter)],
    x_api_key: Annotated[str | None, Header()] = None,
) -> None:
    """Guard for the chat routes: authenticate, then rate-limit, the caller.

    Rejections use the same {"detail": ...} body as every other error in
    the service: 401 for a missing or invalid key, 429 (with Retry-After)
    when the caller's window is exhausted. /health deliberately does not
    use this guard — probes stay unauthenticated and unthrottled.
    """
    client = authenticator.authenticate(x_api_key)
    if client is None:
        raise HTTPException(status_code=401, detail="Missing or invalid API key")
    decision = rate_limiter.check(client.key_id)
    if not decision.allowed:
        retry_after = max(1, math.ceil(decision.retry_after_seconds))
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded",
            headers={"Retry-After": str(retry_after)},
        )
