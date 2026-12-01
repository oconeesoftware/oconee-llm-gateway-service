"""A deterministic in-process provider.

The fake makes the whole service runnable and testable with no API keys and
no network: local development, CI, and demos all exercise the real routing,
validation, and serialization code paths against it.
"""

import json
from collections.abc import AsyncIterator

from llm_gateway.providers.base import CompletionResult, LLMProvider
from llm_gateway.schemas import ChatRequest, Usage


class FakeProvider(LLMProvider):
    name = "fake"

    def _render(self, request: ChatRequest, model: str) -> str:
        last_user_message = next(
            (message.content for message in reversed(request.messages) if message.role == "user"),
            "",
        )
        return (
            f"[fake:{model}] I received your message: \"{last_user_message}\" "
            "This is a deterministic response from the fake provider, used for "
            "local development and automated tests."
        )

    async def complete(self, request: ChatRequest, model: str) -> CompletionResult:
        if request.response_format == "json":
            last_user_message = next(
                (
                    message.content
                    for message in reversed(request.messages)
                    if message.role == "user"
                ),
                "",
            )
            content = json.dumps(
                {"provider": "fake", "model": model, "message": last_user_message}
            )
        else:
            content = self._render(request, model)
        input_tokens = sum(len(message.content.split()) for message in request.messages)
        return CompletionResult(
            content=content,
            model=model,
            usage=Usage(input_tokens=input_tokens, output_tokens=len(content.split())),
        )

    async def stream(self, request: ChatRequest, model: str) -> AsyncIterator[str]:
        content = self._render(request, model)
        words = content.split(" ")
        for index, word in enumerate(words):
            yield word if index == 0 else f" {word}"
