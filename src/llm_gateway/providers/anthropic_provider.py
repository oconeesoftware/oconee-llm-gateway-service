"""Anthropic provider, built on the official AsyncAnthropic client.

Anthropic's API differs from OpenAI's in ways this class absorbs:
system prompts travel as a separate parameter (not a message), the response
content is a list of typed blocks rather than a single string, and current
Claude models no longer accept a temperature parameter. There is also no
native JSON mode, so JSON responses are requested by instruction and then
validated — an unparseable reply raises ProviderError, which lets the
gateway fall back to another provider instead of returning broken JSON.
"""

import json
from collections.abc import AsyncIterator

from anthropic import AnthropicError, AsyncAnthropic
from anthropic.types import MessageParam, TextBlock

from llm_gateway.errors import ProviderError
from llm_gateway.providers.base import CompletionResult, LLMProvider
from llm_gateway.schemas import ChatMessage, ChatRequest, Usage


def _to_anthropic_message(message: ChatMessage) -> MessageParam:
    """Map one non-system gateway message to the SDK's per-role message type."""
    if message.role == "assistant":
        return {"role": "assistant", "content": message.content}
    return {"role": "user", "content": message.content}


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, api_key: str, timeout: float = 30.0) -> None:
        self._client = AsyncAnthropic(api_key=api_key, timeout=timeout)

    async def complete(self, request: ChatRequest, model: str) -> CompletionResult:
        system = "\n".join(
            message.content for message in request.messages if message.role == "system"
        )
        if request.response_format == "json":
            instruction = "Respond with valid JSON only. No prose, no markdown, no code fences."
            system = f"{system}\n{instruction}" if system else instruction
        turns = [
            _to_anthropic_message(message)
            for message in request.messages
            if message.role != "system"
        ]
        try:
            response = await self._client.messages.create(
                model=model,
                messages=turns,
                system=system,
                max_tokens=request.max_tokens,
            )
        except AnthropicError as exc:
            raise ProviderError(f"Anthropic request failed: {exc}") from exc

        content = "".join(
            block.text for block in response.content if isinstance(block, TextBlock)
        )
        if request.response_format == "json":
            try:
                json.loads(content)
            except json.JSONDecodeError as exc:
                raise ProviderError(f"Anthropic returned invalid JSON: {exc}") from exc
        usage = Usage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
        return CompletionResult(content=content, model=response.model, usage=usage)

    async def stream(self, request: ChatRequest, model: str) -> AsyncIterator[str]:
        system = "\n".join(
            message.content for message in request.messages if message.role == "system"
        )
        turns = [
            _to_anthropic_message(message)
            for message in request.messages
            if message.role != "system"
        ]
        try:
            async with self._client.messages.stream(
                model=model,
                messages=turns,
                system=system,
                max_tokens=request.max_tokens,
            ) as stream:
                async for text in stream.text_stream:
                    yield text
        except AnthropicError as exc:
            raise ProviderError(f"Anthropic stream failed: {exc}") from exc
