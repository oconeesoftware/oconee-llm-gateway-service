"""Per-model pricing and cost estimation.

Prices are configuration, not truth: they are the vendors' published list
prices (USD per 1M tokens) at the time of writing, kept in one table so a
price change is a one-line edit. A model missing from the table yields a
cost of None — the gateway reports "unknown" rather than inventing a number.
"""

from dataclasses import dataclass

from llm_gateway.schemas import Usage


@dataclass(frozen=True, slots=True)
class ModelPrice:
    input_per_million: float
    output_per_million: float


MODEL_PRICES: dict[str, ModelPrice] = {
    "gpt-4o-mini": ModelPrice(input_per_million=0.15, output_per_million=0.60),
    "gpt-4o": ModelPrice(input_per_million=2.50, output_per_million=10.00),
    "claude-3-5-haiku-latest": ModelPrice(input_per_million=0.80, output_per_million=4.00),
    "claude-sonnet-4-5": ModelPrice(input_per_million=3.00, output_per_million=15.00),
    "fake-1": ModelPrice(input_per_million=0.0, output_per_million=0.0),
}


def estimate_cost_usd(model: str, usage: Usage) -> float | None:
    """Estimated USD cost of one completion, or None for an unpriced model."""
    price = MODEL_PRICES.get(model)
    if price is None:
        return None
    cost = (
        usage.input_tokens * price.input_per_million
        + usage.output_tokens * price.output_per_million
    ) / 1_000_000
    return round(cost, 6)
