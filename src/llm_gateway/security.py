"""Client API-key authentication and per-key rate limiting.

The gateway's own clients authenticate with an ``X-API-Key`` header. Only
SHA-256 hashes of keys are ever stored or compared — the raw key exists only
in the request that carries it and in the operator's configuration, never in
logs or in memory longer than the comparison takes.

Rate limiting is a fixed window per API key: at most ``rate_limit_requests``
requests in any ``rate_limit_window_seconds`` window. The counters live in
process memory, which keeps the implementation dependency-free; the honest
trade-off is that limits are per process, not global — a multi-instance
deployment would need a shared store (Redis is the usual next step).
"""

import hashlib
import hmac
import time
from collections.abc import Callable
from dataclasses import dataclass


def hash_api_key(raw_key: str) -> str:
    """Hash a raw API key for storage and comparison."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AuthenticatedClient:
    """An authenticated caller. ``key_id`` identifies the key, never the key."""

    key_id: str


class ApiKeyAuthenticator:
    """Checks presented keys against a set of known key hashes.

    An authenticator built with no keys is *disabled*: every request passes
    and is treated as a local caller. That mirrors how the rest of the
    service treats missing configuration (an unconfigured provider is simply
    skipped), and it keeps zero-config local development working.
    """

    def __init__(self, key_hashes: dict[str, str]) -> None:
        # Maps key_id -> SHA-256 hex digest of the raw key.
        self._key_hashes = key_hashes

    @property
    def enabled(self) -> bool:
        return bool(self._key_hashes)

    def authenticate(self, raw_key: str | None) -> AuthenticatedClient | None:
        """Return the client for a valid key, or None if the key is rejected.

        When auth is disabled, any request (key or not) authenticates as a
        shared local client.
        """
        if not self.enabled:
            return AuthenticatedClient(key_id="local")
        if raw_key is None:
            return None
        presented = hash_api_key(raw_key)
        for key_id, known_hash in self._key_hashes.items():
            if hmac.compare_digest(presented, known_hash):
                return AuthenticatedClient(key_id=key_id)
        return None


@dataclass
class _Window:
    started_at: float
    count: int = 0


@dataclass
class RateLimitDecision:
    allowed: bool
    retry_after_seconds: float = 0.0


class FixedWindowRateLimiter:
    """Per-key fixed-window rate limiter with an injectable clock."""

    def __init__(
        self,
        max_requests: int,
        window_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._clock = clock
        self._windows: dict[str, _Window] = {}

    def check(self, key_id: str) -> RateLimitDecision:
        """Record one request for ``key_id`` and say whether it is allowed."""
        now = self._clock()
        window = self._windows.get(key_id)
        if window is None or now - window.started_at >= self._window_seconds:
            window = _Window(started_at=now)
            self._windows[key_id] = window
        if window.count >= self._max_requests:
            retry_after = self._window_seconds - (now - window.started_at)
            return RateLimitDecision(allowed=False, retry_after_seconds=retry_after)
        window.count += 1
        return RateLimitDecision(allowed=True)
