"""Unit tests for the routing/fallback logic — the heart of the service."""

import pytest

from llm_gateway.errors import AllProvidersFailedError, ProviderError
from llm_gateway.providers import FakeProvider
from llm_gateway.providers.base import CompletionResult, LLMProvider
from llm_gateway.schemas import ChatRequest, ProviderName, Usage
from llm_gateway.services import GatewayService

DEFAULT_MODELS: dict[ProviderName, str] = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-latest",
    "fake": "fake-1",
}


class FailingProvider(LLMProvider):
    name = "openai"

    async def complete(self, request: ChatRequest, model: str) -> CompletionResult:
        raise ProviderError("simulated outage")


def request() -> ChatRequest:
    return ChatRequest(messages=[{"role": "user", "content": "Ping"}])


async def test_falls_back_to_next_provider_on_failure() -> None:
    providers: dict[ProviderName, LLMProvider] = {
        "openai": FailingProvider(),
        "fake": FakeProvider(),
    }
    gateway = GatewayService(
        providers=providers, default_provider="openai", default_models=DEFAULT_MODELS
    )

    response = await gateway.chat(request())

    assert response.provider == "fake"
    assert "Ping" in response.content


async def test_requested_provider_is_tried_first() -> None:
    providers: dict[ProviderName, LLMProvider] = {"fake": FakeProvider()}
    gateway = GatewayService(
        providers=providers, default_provider="fake", default_models=DEFAULT_MODELS
    )

    response = await gateway.chat(
        ChatRequest(
            messages=[{"role": "user", "content": "Ping"}],
            provider="fake",
            model="fake-2",
        )
    )

    assert response.provider == "fake"
    assert response.model == "fake-2"


async def test_all_providers_failed_raises_with_details() -> None:
    providers: dict[ProviderName, LLMProvider] = {"openai": FailingProvider()}
    gateway = GatewayService(
        providers=providers, default_provider="openai", default_models=DEFAULT_MODELS
    )

    with pytest.raises(AllProvidersFailedError) as excinfo:
        await gateway.chat(request())

    assert excinfo.value.errors == {"openai": "simulated outage"}


def test_usage_total_tokens() -> None:
    usage = Usage(input_tokens=11, output_tokens=7)

    assert usage.total_tokens == 18


class PricedProvider(LLMProvider):
    name = "openai"

    async def complete(self, request: ChatRequest, model: str) -> CompletionResult:
        return CompletionResult(
            content="priced reply",
            model="gpt-4o-mini",
            usage=Usage(input_tokens=1_000_000, output_tokens=1_000_000),
        )


async def test_chat_response_carries_estimated_cost() -> None:
    providers: dict[ProviderName, LLMProvider] = {"openai": PricedProvider()}
    gateway = GatewayService(
        providers=providers, default_provider="openai", default_models=DEFAULT_MODELS
    )

    response = await gateway.chat(request())

    assert response.estimated_cost_usd == 0.75
