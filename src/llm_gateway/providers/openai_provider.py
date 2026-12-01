"""OpenAI provider, built on the official AsyncOpenAI client."""

from collections.abc import AsyncIterator

from openai import AsyncOpenAI, OpenAIError
from openai.types.chat import ChatCompletionMessageParam

from llm_gateway.errors import ProviderError
from llm_gateway.providers.base import CompletionResult, LLMProvider
from llm_gateway.schemas import ChatMessage, ChatRequest, Usage


def _to_openai_message(message: ChatMessage) -> ChatCompletionMessageParam:
    """Map one gateway message to the SDK's per-role message type."""
    if message.role == "system":
        return {"role": "system", "content": message.content}
    if message.role == "assistant":
        return {"role": "assistant", "content": message.content}
    return {"role": "user", "content": message.content}


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(self, api_key: str, timeout: float = 30.0) -> None:
        self._client = AsyncOpenAI(api_key=api_key, timeout=timeout)

    async def complete(self, request: ChatRequest, model: str) -> CompletionResult:
        messages = [_to_openai_message(message) for message in request.messages]
        try:
            response = await self._client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                response_format=(
                    {"type": "json_object"}
                    if request.response_format == "json"
                    else {"type": "text"}
                ),
            )
        except OpenAIError as exc:
            raise ProviderError(f"OpenAI request failed: {exc}") from exc

        content = response.choices[0].message.content or ""
        usage = Usage(
            input_tokens=response.usage.prompt_tokens if response.usage else 0,
            output_tokens=response.usage.completion_tokens if response.usage else 0,
        )
        return CompletionResult(content=content, model=response.model, usage=usage)

    async def stream(self, request: ChatRequest, model: str) -> AsyncIterator[str]:
        messages = [_to_openai_message(message) for message in request.messages]
        try:
            stream = await self._client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                stream=True,
            )
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except OpenAIError as exc:
            raise ProviderError(f"OpenAI stream failed: {exc}") from exc
