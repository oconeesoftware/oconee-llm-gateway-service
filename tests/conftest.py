"""Shared fixtures: an app whose gateway is backed only by the fake provider.

Tests never touch the network or a real API key — the fake provider is
deterministic, so assertions can be exact.
"""

import pytest
from fastapi.testclient import TestClient

from llm_gateway.api.dependencies import get_gateway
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
