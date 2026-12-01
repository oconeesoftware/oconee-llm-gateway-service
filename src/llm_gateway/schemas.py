"""Request and response schemas for the gateway API.

These Pydantic models are the API contract: FastAPI validates every incoming
request against them and serializes every response through them.
"""

from typing import Literal

from pydantic import BaseModel, Field

ProviderName = Literal["openai", "anthropic", "fake"]
Role = Literal["system", "user", "assistant"]


class ChatMessage(BaseModel):
    role: Role
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)
    provider: ProviderName | None = None
    model: str | None = None
    max_tokens: int = Field(default=1024, gt=0, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    response_format: Literal["text", "json"] = "text"


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class ChatResponse(BaseModel):
    id: str
    provider: ProviderName
    model: str
    content: str
    usage: Usage
    latency_ms: float
    estimated_cost_usd: float | None = None


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    providers: dict[str, bool]


class StreamDelta(BaseModel):
    """One chunk of a streamed completion (server-sent event payload)."""

    type: Literal["delta"] = "delta"
    content: str


class StreamDone(BaseModel):
    """Terminal event of a successful stream, with usage and timing."""

    type: Literal["done"] = "done"
    provider: ProviderName
    model: str
    usage: Usage
    latency_ms: float
    estimated_cost_usd: float | None = None


class StreamError(BaseModel):
    """Terminal event of a failed stream."""

    type: Literal["error"] = "error"
    detail: str


StreamEvent = StreamDelta | StreamDone | StreamError
