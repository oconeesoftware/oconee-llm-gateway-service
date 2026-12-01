# Learning notes

This project is built in steps. Each step is a small, reviewable change with
its own explanation here — read the step, then read the diff.

## Step 1 — Service skeleton: routing, fallback, and tests

**What exists now**

- A FastAPI application built by a factory (`create_app` in `main.py`), with
  two endpoints: `GET /health` and `POST /v1/chat`.
- Typed configuration (`config.py`): settings come from environment variables
  with the `LLM_GATEWAY_` prefix and are validated by Pydantic at startup.
  API keys are `SecretStr`, so they can't leak into logs by accident.
- The API contract as Pydantic models (`schemas.py`): FastAPI validates
  requests against them (try sending an empty `messages` list — you get a
  `422` with a precise error) and serializes responses through them.
- A provider interface (`providers/base.py`): an abstract class with one
  async method, `complete()`. Three implementations:
  - `OpenAIProvider` — wraps `AsyncOpenAI.chat.completions.create`.
  - `AnthropicProvider` — wraps `AsyncAnthropic.messages.create`, and absorbs
    the API differences (system prompt as a separate parameter, content as
    typed blocks, current Claude models taking no temperature parameter).
  - `FakeProvider` — deterministic, no network. This is what makes the whole
    service testable offline.
- The gateway service (`services/gateway.py`): pure business logic, no HTTP.
  It tries the requested provider first, falls back through the others on
  `ProviderError`, and raises `AllProvidersFailedError` only when all fail.
  The route handler translates that one exception into an HTTP `502`.
- Dependency injection (`api/dependencies.py`): the gateway is built once
  from settings — a provider is only included if its key is configured — and
  injected into routes with `Depends`. Tests override that dependency to
  substitute a fake-backed gateway.
- Tests (`tests/`): API tests through FastAPI's `TestClient` (health, chat,
  validation errors) and unit tests for the fallback logic, including a
  deliberately failing provider. No test touches the network.
- Tooling: `ruff` for lint, `mypy --strict` for types, GitHub Actions CI,
  and a Dockerfile.

**Concepts to take away**

- *Dependency inversion*: the gateway depends on the `LLMProvider`
  interface, not on OpenAI's or Anthropic's SDKs. Vendor code is an adapter
  at the edge of the system.
- *Async end to end*: route handlers, the service, and both SDK clients are
  `async`, so one process can hold many in-flight LLM calls without threads.
- *Fail at the boundary*: invalid input is rejected by schema validation
  before any business logic runs; a misconfigured environment fails at
  startup, not mid-request.

**Try it yourself**

1. Run `pytest` and `uvicorn llm_gateway.main:app --reload`, then open
   `http://localhost:8000/docs` and call `POST /v1/chat` from the Swagger UI.
2. Add a real key to `.env` and watch `/health` flip that provider to `true`.
3. In `tests/test_gateway.py`, add a provider that fails *and* a fake, and
   prove the gateway still answers — then break the fake and watch the
   `AllProvidersFailedError` test pattern catch it.

## Step 2 — Streaming responses (server-sent events)

**What was added**

- A `stream()` method on the provider interface. The base class provides a
  default — complete the request, yield the whole text once — so every
  provider streams; OpenAI and Anthropic override it with true token
  streaming (`stream=True` on chat completions; `messages.stream()` with its
  `text_stream` on Anthropic), and the fake yields word by word.
- `GatewayService.stream_chat()`: an async generator yielding typed events —
  `StreamDelta` per chunk, then one terminal `StreamDone` (provider, model,
  usage, latency) or `StreamError`.
- `POST /v1/chat/stream`: a FastAPI `StreamingResponse` with media type
  `text/event-stream`, serializing each event as an SSE `data:` line.

**The design decision worth understanding: fallback has a commit point.**
For a normal request, fallback is invisible — no output exists until a
provider succeeds. In a stream, the client starts receiving text
immediately, and text from two different models spliced together is worse
than an honest error. So the gateway peeks at the *first* chunk before
committing: a provider that fails before producing anything falls back
silently, exactly like Step 1; a provider that fails *after* the first
delta ends the stream with an error event instead. That rule is encoded in
`tests/test_stream.py` — one test per case.

**One honest simplification**: streamed responses estimate token usage from
word counts, because the two SDKs report streaming usage differently
(OpenAI in a final usage chunk, Anthropic across message events). Wiring
each provider's native usage through the stream interface is a clean
follow-up refactor.

**Try it yourself**

1. `curl -N localhost:8000/v1/chat/stream -H 'Content-Type: application/json'
   -d '{"messages":[{"role":"user","content":"Hello gateway"}]}'` and watch
   the events arrive one at a time.
2. Read `stream_chat()` and find the exact line where fallback stops being
   possible. Then read the mid-stream test and see it enforced.

## Step 3 — (next) Cost estimation and structured outputs

Per-model pricing applied to token usage, and a JSON-schema response mode.
