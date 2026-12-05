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

## Step 3 — Cost estimation and JSON mode

**What changed**

- A pricing module (`pricing.py`): one table of published per-model prices
  (USD per 1M input/output tokens) and one function, `estimate_cost_usd`.
  Every chat response — and the terminal event of every stream — now carries
  `estimated_cost_usd`. A model that isn't in the table returns `None`:
  the API says "unknown" instead of inventing a number.
- A `response_format` field on the request: `"text"` (default) or `"json"`.
  The interesting part is how differently the providers support it:
  - OpenAI has a native JSON mode — the provider passes
    `response_format={"type": "json_object"}` to the SDK.
  - Anthropic has no equivalent switch, so the provider appends a
    "valid JSON only" instruction to the system prompt and then *validates*
    the reply with `json.loads`. An unparseable reply raises `ProviderError`
    — which means the Step 1 fallback machinery automatically retries on the
    next provider instead of returning broken JSON to the client.
  - The fake provider returns a small JSON object, so JSON mode is fully
    testable offline.

**Concepts to take away**

- *One contract, uneven capabilities*: a gateway's job is to hide vendor
  differences, but the honest way to hide them differs — a native flag where
  one exists, instruction + validation where it doesn't.
- *Validation as control flow*: parsing the response isn't just checking;
  failing the check feeds the existing error path, so a quality problem gets
  the same recovery as an outage.
- *Prices are configuration*: rates change, so they live in one table at the
  edge of the system, and "unpriced" is an explicit state, not a zero.

**Try it yourself**

1. `curl -s localhost:8000/v1/chat -H 'Content-Type: application/json' -d
   '{"messages":[{"role":"user","content":"Hi"}], "response_format":"json"}'`
   and pipe the `content` field through `python -m json.tool`.
2. Add a row to `MODEL_PRICES` for a model you use, with its real published
   price, and watch estimates appear for it.
3. In `tests/test_pricing.py`, change one expected value and confirm the
   suite catches the arithmetic — cost code should be boring and exact.

## Step 4 — API-key authentication and rate limiting

**What was added**

- Client API keys on the two chat endpoints, sent as an `X-API-Key` header.
  Keys are configured with `LLM_GATEWAY_API_KEYS` as a comma-separated list
  (the same environment-driven settings pattern as everything else) and are
  **hashed with SHA-256 at startup** — the service keeps only the hashes, and
  comparisons use `hmac.compare_digest`, so neither logs nor a memory dump
  can leak a usable key.
- A guard dependency (`require_client` in `api/dependencies.py`) that runs
  before both chat handlers: authenticate first, then rate-limit. Failures
  use the service's existing error shape — `401 {"detail": "Missing or
  invalid API key"}` and `429 {"detail": "Rate limit exceeded"}` with a
  `Retry-After` header.
- A fixed-window rate limiter (`security.py`): at most
  `LLM_GATEWAY_RATE_LIMIT_REQUESTS` requests (default 60) per
  `LLM_GATEWAY_RATE_LIMIT_WINDOW_SECONDS` (default 60) **per key**, so one
  noisy client can't consume another client's quota. Its clock is
  injectable, which is how the tests prove window recovery without sleeping.
- `/health` is deliberately *not* guarded: load balancers and uptime probes
  don't have API keys, and a health check that can return 401/429 is worse
  than useless during an incident.

**Concepts to take away**

- *Disabled means absent*: with no keys configured, auth is off and local
  development works with zero configuration — the same convention as the
  fake provider and the optional vendor keys. Turning auth on is purely a
  deployment decision.
- *Hash, don't store*: anything you would be embarrassed to see in a log
  file should only ever exist as a hash (or a `SecretStr`) inside the
  process.
- *Order matters in a guard*: authentication runs before rate limiting, so
  an unauthenticated caller can't burn a real client's quota — and the two
  rejections stay distinguishable (401 vs 429).

**One honest limitation**: the limiter's counters live in process memory.
That's fine for a single instance, but N replicas each allow N× the limit,
and a restart resets every window. A shared store (Redis, with the same
`check(key_id)` interface) is the production follow-up — the limiter is one
small class precisely so that swap stays small.

**Try it yourself**

1. Start the service with `LLM_GATEWAY_API_KEYS=test-key` and call
   `POST /v1/chat` three ways: no header (401), a wrong key (401), and
   `-H 'X-API-Key: test-key'` (200).
2. Set `LLM_GATEWAY_RATE_LIMIT_REQUESTS=3`, send four requests with the
   key, and read the `Retry-After` header on the 429. Wait it out and watch
   the same key succeed again.
3. In `tests/test_auth.py`, find the test that drives the limiter with a
   fake clock — then lower `max_requests` there and watch exactly which
   assertions move.
