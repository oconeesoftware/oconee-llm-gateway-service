"""Step 4 tests: API-key authentication and per-key rate limiting.

Two layers: HTTP tests against an app with one key configured (auth_client),
and unit tests for the limiter's window logic with a controllable clock.
"""

import json

from fastapi.testclient import TestClient
from tests.conftest import TEST_API_KEY, secured_client

from llm_gateway.security import ApiKeyAuthenticator, FixedWindowRateLimiter, hash_api_key

CHAT = {"messages": [{"role": "user", "content": "Hello gateway"}]}
AUTH = {"X-API-Key": TEST_API_KEY}


def test_valid_key_is_accepted(auth_client: TestClient) -> None:
    response = auth_client.post("/v1/chat", json=CHAT, headers=AUTH)

    assert response.status_code == 200
    assert response.json()["provider"] == "fake"


def test_missing_key_is_rejected_with_401(auth_client: TestClient) -> None:
    response = auth_client.post("/v1/chat", json=CHAT)

    assert response.status_code == 401
    assert response.json() == {"detail": "Missing or invalid API key"}


def test_wrong_key_is_rejected_with_401(auth_client: TestClient) -> None:
    response = auth_client.post("/v1/chat", json=CHAT, headers={"X-API-Key": "not-the-key"})

    assert response.status_code == 401
    assert response.json() == {"detail": "Missing or invalid API key"}


def test_stream_requires_a_valid_key(auth_client: TestClient) -> None:
    rejected = auth_client.post("/v1/chat/stream", json=CHAT)
    assert rejected.status_code == 401

    response = auth_client.post("/v1/chat/stream", json=CHAT, headers=AUTH)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert '"done"' in response.text


def test_json_mode_works_behind_auth(auth_client: TestClient) -> None:
    response = auth_client.post(
        "/v1/chat",
        json={**CHAT, "response_format": "json"},
        headers=AUTH,
    )

    assert response.status_code == 200
    payload = json.loads(response.json()["content"])
    assert payload["message"] == "Hello gateway"


def test_health_stays_open_when_auth_is_enabled(auth_client: TestClient) -> None:
    response = auth_client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_rate_limit_returns_429_with_retry_after() -> None:
    client = secured_client(rate_limit_requests=3)

    for _ in range(3):
        assert client.post("/v1/chat", json=CHAT, headers=AUTH).status_code == 200

    response = client.post("/v1/chat", json=CHAT, headers=AUTH)
    assert response.status_code == 429
    assert response.json() == {"detail": "Rate limit exceeded"}
    retry_after = int(response.headers["Retry-After"])
    assert 1 <= retry_after <= 60


def test_rate_limit_is_per_key() -> None:
    client = secured_client(rate_limit_requests=1, api_keys=[TEST_API_KEY, "second-key"])

    assert client.post("/v1/chat", json=CHAT, headers=AUTH).status_code == 200
    assert client.post("/v1/chat", json=CHAT, headers=AUTH).status_code == 429
    # A different key has its own window and is unaffected.
    other = client.post("/v1/chat", json=CHAT, headers={"X-API-Key": "second-key"})
    assert other.status_code == 200


def test_authenticator_rejects_unknown_and_accepts_known_keys() -> None:
    authenticator = ApiKeyAuthenticator({"key-1": hash_api_key("s3cret")})

    client = authenticator.authenticate("s3cret")
    assert client is not None
    assert client.key_id == "key-1"
    assert authenticator.authenticate("wrong") is None
    assert authenticator.authenticate(None) is None


def test_authenticator_with_no_keys_is_disabled() -> None:
    authenticator = ApiKeyAuthenticator({})

    assert not authenticator.enabled
    assert authenticator.authenticate(None) is not None


def test_rate_limiter_recovers_after_the_window() -> None:
    now = [1000.0]
    limiter = FixedWindowRateLimiter(
        max_requests=2, window_seconds=60.0, clock=lambda: now[0]
    )

    assert limiter.check("key-1").allowed
    assert limiter.check("key-1").allowed
    blocked = limiter.check("key-1")
    assert not blocked.allowed
    assert blocked.retry_after_seconds == 60.0

    now[0] += 30.0
    still_blocked = limiter.check("key-1")
    assert not still_blocked.allowed
    assert still_blocked.retry_after_seconds == 30.0

    now[0] += 30.0
    assert limiter.check("key-1").allowed


def test_rate_limiter_tracks_keys_independently() -> None:
    limiter = FixedWindowRateLimiter(max_requests=1, window_seconds=60.0, clock=lambda: 0.0)

    assert limiter.check("key-1").allowed
    assert not limiter.check("key-1").allowed
    assert limiter.check("key-2").allowed
