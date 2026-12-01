"""A deterministic in-process provider.

The fake makes the whole service runnable and testable with no API keys and
no network: local development, CI, and demos all exercise the real routing,
validation, and serialization code paths against it.
"""

from llm_gateway.providers.base import CompletionResult, LLMProvider
from llm_gateway.schemas import ChatRequest, Usage


class FakeProvider(LLMProvider):
    name = "fake"

    async def complete(self, request: ChatRequest, model: str) -> CompletionResult:
        last_user_message = next(
            (message.content for message in reversed(request.messages) if message.role == "user"),
            "",
        )
        content = (
            f"[fake:{model}] I received your message: \"{last_user_message}\" "
            "This is a deterministic response from the fake provider, used for "
            "local development and automated tests."
        )
        input_tokens = sum(len(message.content.split()) for message in request.messages)
        return CompletionResult(
            content=content,
            model=model,
            usage=Usage(input_tokens=input_tokens, output_tokens=len(content.split())),
        )
