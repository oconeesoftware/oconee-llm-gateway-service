"""The provider abstraction.

Every LLM vendor sits behind the same small interface: take a ChatRequest and
a model name, return a CompletionResult. The gateway service only ever talks
to this interface, so adding a provider never touches routing code — the
dependency inversion that keeps the service testable and extensible.
"""

from abc import ABC, abstractmethod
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
