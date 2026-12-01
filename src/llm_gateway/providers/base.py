"""The provider abstraction.

Every LLM vendor sits behind the same small interface: take a ChatRequest and
a model name, return a CompletionResult. The gateway service only ever talks
to this interface, so adding a provider never touches routing code — the
dependency inversion that keeps the service testable and extensible.
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import ClassVar

from llm_gateway.schemas import ChatRequest, ProviderName, Usage


@dataclass(frozen=True, slots=True)
class CompletionResult:
    content: str
    model: str
    usage: Usage


class LLMProvider(ABC):
    """A chat-completion provider (OpenAI, Anthropic, a test fake, ...)."""

    name: ClassVar[ProviderName]

    @abstractmethod
    async def complete(self, request: ChatRequest, model: str) -> CompletionResult:
        """Complete a chat request or raise ProviderError."""
        raise NotImplementedError

    async def stream(self, request: ChatRequest, model: str) -> AsyncIterator[str]:
        """Stream a completion as text chunks.

        The default implementation completes in one shot and yields the whole
        response as a single chunk, so a provider without native streaming
        support still works behind the streaming endpoint. Providers with
        native streaming override this.
        """
        result = await self.complete(request, model)
        yield result.content
