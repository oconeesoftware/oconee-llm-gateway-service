"""Gateway exception types.

Providers raise ProviderError; the gateway service converts "every provider
failed" into AllProvidersFailedError, which the API layer maps to HTTP 502.
"""


class GatewayError(Exception):
    """Base class for all gateway errors."""


class ProviderError(GatewayError):
    """A single provider failed to complete a request."""


class ProviderNotConfiguredError(ProviderError):
    """A provider was requested that has no credentials configured."""


class AllProvidersFailedError(GatewayError):
    """Every provider in the attempt order failed."""

    def __init__(self, errors: dict[str, str]) -> None:
        self.errors = errors
        detail = "; ".join(f"{name}: {message}" for name, message in errors.items())
        super().__init__(f"All providers failed ({detail})")
