"""The gateway service: routing and fallback across providers.

A request names a provider (or accepts the configured default). The gateway
tries providers in order — the requested one first, then the remaining
configured providers — and returns the first success. Only when every
provider has failed does the caller see an error, so a single vendor outage
never takes the API down.
"""

import time
from collections.abc import Mapping
from uuid import uuid4

from llm_gateway.errors import AllProvidersFailedError, ProviderError
from llm_gateway.providers.base import LLMProvider
from llm_gateway.schemas import ChatRequest, ChatResponse, ProviderName


class GatewayService:
    def __init__(
        self,
        providers: Mapping[ProviderName, LLMProvider],
        default_provider: ProviderName,
        default_models: Mapping[ProviderName, str],
    ) -> None:
        if not providers:
            raise ValueError("GatewayService requires at least one provider")
        self._providers = dict(providers)
        self._default_provider = default_provider
        self._default_models = dict(default_models)

    def available_providers(self) -> dict[str, bool]:
        """Which providers are configured in this process."""
        return {name: name in self._providers for name in ("openai", "anthropic", "fake")}

    def _attempt_order(self, requested: ProviderName | None) -> list[ProviderName]:
        first = requested or self._default_provider
        order: list[ProviderName] = []
        if first in self._providers:
            order.append(first)
        for name in self._providers:
            if name not in order:
                order.append(name)
        return order

    async def chat(self, request: ChatRequest) -> ChatResponse:
        errors: dict[str, str] = {}
        for name in self._attempt_order(request.provider):
            provider = self._providers[name]
            model = request.model or self._default_models[name]
            started = time.perf_counter()
            try:
                result = await provider.complete(request, model)
            except ProviderError as exc:
                errors[name] = str(exc)
                continue
            latency_ms = (time.perf_counter() - started) * 1000
            return ChatResponse(
                id=f"chatcmpl-{uuid4().hex[:24]}",
                provider=name,
                model=result.model,
                content=result.content,
                usage=result.usage,
                latency_ms=round(latency_ms, 2),
            )
        raise AllProvidersFailedError(errors)
