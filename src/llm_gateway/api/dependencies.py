"""FastAPI dependencies: how the app builds and shares its services.

The gateway is constructed once from settings (a provider is only included
when its API key is configured) and injected into routes with Depends, which
is what lets tests substitute a gateway backed by the fake provider.
"""

from functools import lru_cache

from llm_gateway.config import Settings, get_settings
from llm_gateway.providers import AnthropicProvider, FakeProvider, LLMProvider, OpenAIProvider
from llm_gateway.schemas import ProviderName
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
