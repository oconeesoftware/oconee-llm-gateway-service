"""Shared fixtures: an app whose gateway is backed only by the fake provider.

Tests never touch the network or a real API key — the fake provider is
deterministic, so assertions can be exact.
"""

import pytest
from fastapi.testclient import TestClient

from llm_gateway.api.dependencies import (
    build_authenticator,
    build_rate_limiter,
    get_authenticator,
    get_gateway,
    get_rate_limiter,
)
from llm_gateway.config import Settings
from llm_gateway.main import create_app
from llm_gateway.providers import FakeProvider
from llm_gateway.services import GatewayService


def fake_gateway() -> GatewayService:
    return GatewayService(
        providers={"fake": FakeProvider()},
        default_provider="fake",
        default_models={"fake": "fake-1"},
    )


@pytest.fixture
def client() -> TestClient:
    app = create_app(Settings(environment="test"))
    app.dependency_overrides[get_gateway] = fake_gateway
    return TestClient(app)


TEST_API_KEY = "test-secret-key"


def secured_client(
    rate_limit_requests: int = 60,
    rate_limit_window_seconds: float = 60.0,
    api_keys: list[str] | None = None,
) -> TestClient:
    """An app with API keys configured and a small, testable rate limit."""
    settings = Settings(
        environment="test",
        api_keys=api_keys if api_keys is not None else [TEST_API_KEY],
        rate_limit_requests=rate_limit_requests,
        rate_limit_window_seconds=rate_limit_window_seconds,
    )
    app = create_app(settings)
    authenticator = build_authenticator(settings)
    rate_limiter = build_rate_limiter(settings)
    app.dependency_overrides[get_gateway] = fake_gateway
    app.dependency_overrides[get_authenticator] = lambda: authenticator
    app.dependency_overrides[get_rate_limiter] = lambda: rate_limiter
    return TestClient(app)


@pytest.fixture
def auth_client() -> TestClient:
    return secured_client()
