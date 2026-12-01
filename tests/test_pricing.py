"""Unit tests for cost estimation."""

from llm_gateway.pricing import estimate_cost_usd
from llm_gateway.schemas import Usage


def test_known_model_cost_math() -> None:
    # gpt-4o-mini: $0.15 input + $0.60 output per 1M tokens.
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000)

    assert estimate_cost_usd("gpt-4o-mini", usage) == 0.75


def test_partial_usage_scales_linearly() -> None:
    usage = Usage(input_tokens=2_000, output_tokens=500)

    assert estimate_cost_usd("gpt-4o-mini", usage) == 0.0006


def test_unknown_model_cost_is_none_not_invented() -> None:
    usage = Usage(input_tokens=100, output_tokens=100)

    assert estimate_cost_usd("some-unpriced-model", usage) is None


def test_fake_model_costs_zero() -> None:
    usage = Usage(input_tokens=100, output_tokens=100)

    assert estimate_cost_usd("fake-1", usage) == 0.0
