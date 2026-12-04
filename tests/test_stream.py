"""Tests for streaming: SSE over HTTP and the gateway's stream fallback rules."""

import json
from collections.abc import AsyncIterator

from fastapi.testclient import TestClient

from llm_gateway.errors import ProviderError
from llm_gateway.providers import FakeProvider
from llm_gateway.providers.base import CompletionResult, LLMProvider
from llm_gateway.schemas import ChatRequest, ProviderName, StreamEvent
from llm_gateway.services import GatewayService

DEFAULT_MODELS: dict[ProviderName, str] = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-latest",
    "fake": "fake-1",
}


def parse_sse(body: str) -> list[dict]:
    return [json.loads(line.removeprefix("data: ")) for line in body.splitlines() if line]


def test_stream_endpoint_emits_deltas_then_done(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/stream",
        json={"messages": [{"role": "user", "content": "Hello gateway"}]},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    deltas = [event for event in events if event["type"] == "delta"]
    assert deltas, "expected at least one delta event"
    assert "Hello gateway" in "".join(event["content"] for event in deltas)
    done = events[-1]
    assert done["type"] == "done"
    assert done["provider"] == "fake"
    assert done["usage"]["output_tokens"] > 0


class FailingProvider(LLMProvider):
    name = "openai"

    async def complete(self, request: ChatRequest, model: str) -> CompletionResult:
        raise ProviderError("simulated outage")


class MidStreamFailingProvider(LLMProvider):
    name = "openai"

    async def complete(self, request: ChatRequest, model: str) -> CompletionResult:
        raise ProviderError("unused")

    async def stream(self, request: ChatRequest, model: str) -> AsyncIterator[str]:
        yield "partial "
        raise ProviderError("connection dropped")


async def collect(gateway: GatewayService) -> list[StreamEvent]:
    request = ChatRequest(messages=[{"role": "user", "content": "Ping"}])
    return [event async for event in gateway.stream_chat(request)]


async def test_stream_falls_back_when_provider_fails_before_first_delta() -> None:
    providers: dict[ProviderName, LLMProvider] = {
        "openai": FailingProvider(),
        "fake": FakeProvider(),
    }
    gateway = GatewayService(
        providers=providers, default_provider="openai", default_models=DEFAULT_MODELS
    )

    events = await collect(gateway)

    assert events[-1].type == "done"
    assert events[-1].provider == "fake"


async def test_stream_reports_error_when_provider_fails_mid_stream() -> None:
    providers: dict[ProviderName, LLMProvider] = {
        "openai": MidStreamFailingProvider(),
        "fake": FakeProvider(),
    }
    gateway = GatewayService(
        providers=providers, default_provider="openai", default_models=DEFAULT_MODELS
    )

    events = await collect(gateway)

    # Partial output was already delivered, so there is no fallback: the
    # stream ends with an error event naming the failure.
    assert [event.type for event in events] == ["delta", "error"]
    assert "mid-stream" in events[-1].detail


async def test_stream_all_providers_failed_yields_error_event() -> None:
    providers: dict[ProviderName, LLMProvider] = {"openai": FailingProvider()}
    gateway = GatewayService(
        providers=providers, default_provider="openai", default_models=DEFAULT_MODELS
    )

    events = await collect(gateway)

    assert len(events) == 1
    assert events[0].type == "error"
