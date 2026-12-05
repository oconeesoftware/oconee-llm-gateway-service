"""HTTP routes. Handlers stay thin: validate, delegate, translate errors."""

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from llm_gateway import __version__
from llm_gateway.api.dependencies import get_gateway, require_client
from llm_gateway.errors import AllProvidersFailedError
from llm_gateway.schemas import ChatRequest, ChatResponse, HealthResponse
from llm_gateway.services import GatewayService

router = APIRouter()
GatewayDep = Annotated[GatewayService, Depends(get_gateway)]
# Step 4 guard: both chat routes authenticate and rate-limit the caller.
# /health is intentionally not guarded — it is the probe endpoint.
ClientGuard = Depends(require_client)


@router.get("/health", response_model=HealthResponse)
async def health(gateway: GatewayDep) -> HealthResponse:
    return HealthResponse(
        status="ok",
        version=__version__,
        providers=gateway.available_providers(),
    )


@router.post("/v1/chat", response_model=ChatResponse, dependencies=[ClientGuard])
async def chat(request: ChatRequest, gateway: GatewayDep) -> ChatResponse:
    try:
        return await gateway.chat(request)
    except AllProvidersFailedError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/v1/chat/stream", dependencies=[ClientGuard])
async def chat_stream(request: ChatRequest, gateway: GatewayDep) -> StreamingResponse:
    """The same completion as /v1/chat, streamed as server-sent events."""

    async def event_source() -> AsyncIterator[str]:
        async for event in gateway.stream_chat(request):
            yield f"data: {event.model_dump_json()}\n\n"

    return StreamingResponse(event_source(), media_type="text/event-stream")
