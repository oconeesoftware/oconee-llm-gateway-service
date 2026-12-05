# LLM Gateway Service

A production-grade Python microservice that exposes **one chat API over
multiple LLM providers** (OpenAI and Anthropic), with automatic fallback when
a provider fails. Built with FastAPI, Pydantic v2, and fully async provider
clients.

## Why this exists

Applications that call a single LLM vendor inherit that vendor's outages,
rate limits, and pricing. This service puts a small, typed, testable gateway
in front of the vendors:

- **One contract** — clients send an OpenAI-style chat request and always get
  the same response shape back, whichever provider served it.
- **Fallback routing** — if the requested provider errors, the gateway tries
  the next configured provider before the caller ever sees a failure.
- **Usage and latency on every response** — token counts and timing are part
  of the response schema, not an afterthought.
- **Streaming** — `POST /v1/chat/stream` delivers tokens as server-sent
  events, with the same fallback rules up to the first token.
- **Runnable with zero API keys** — a deterministic fake provider is built in,
  so local development, CI, and demos exercise the real code paths offline.
- **Client authentication and rate limiting** — optional per-client API keys
  (`X-API-Key` header, stored only as SHA-256 hashes) with a per-key
  fixed-window rate limit on the chat endpoints.

## Architecture

```
            ┌─────────────┐      ┌──────────────────┐
  client ──▶│  FastAPI     │─────▶│  GatewayService   │
            │  routes      │      │  routing/fallback │
            └─────────────┘      └────────┬─────────┘
                                          │  LLMProvider (interface)
                          ┌───────────────┼────────────────┐
                          ▼               ▼                ▼
                     OpenAIProvider  AnthropicProvider  FakeProvider
                     (AsyncOpenAI)   (AsyncAnthropic)   (deterministic)
```

The HTTP layer depends on the gateway service; the gateway depends only on
the `LLMProvider` interface. Adding a provider means writing one class —
routing, validation, and serialization never change.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env        # add any provider keys you have; none are required
uvicorn llm_gateway.main:app --reload
```

With no keys configured, the service runs on the fake provider:

```bash
curl -s localhost:8000/v1/chat -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Hello gateway"}]
}'
```

```json
{
  "id": "chatcmpl-…",
  "provider": "fake",
  "model": "fake-1",
  "content": "[fake:fake-1] I received your message: \"Hello gateway\" …",
  "usage": {"input_tokens": 2, "output_tokens": 21},
  "latency_ms": 0.42
}
```

Interactive API docs are served at `/docs` (Swagger UI) and `/redoc`.

## API

| Method | Path             | Description                                        |
| ------ | ---------------- | -------------------------------------------------- |
| GET    | `/health`        | Service status and which providers are configured  |
| POST   | `/v1/chat`       | Chat completion with provider fallback             |
| POST   | `/v1/chat/stream` | The same completion, streamed as server-sent events |

`POST /v1/chat` accepts `messages` (required), and optional `provider`,
`model`, `max_tokens` (1–8192), `temperature` (0–2), and `response_format`
(`"text"` or `"json"`). Responses include the serving `provider` and
`model`, token `usage`, `latency_ms`, and `estimated_cost_usd` (from the
per-model pricing table; `null` for unpriced models). When every configured
provider fails, the API returns `502` with the per-provider errors.

`POST /v1/chat/stream` takes the same request and responds with
server-sent events: a series of `{"type": "delta", "content": …}` events,
then one terminal `{"type": "done", …}` carrying usage and latency — or a
`{"type": "error", …}` event if the stream fails.

When API keys are configured (see below), both chat endpoints require an
`X-API-Key` header: a missing or invalid key returns `401`, and exceeding
the per-key rate limit returns `429` with a `Retry-After` header.
`GET /health` is never authenticated or throttled, so probes keep working.

## Configuration

All configuration is environment-driven and validated at startup
(`LLM_GATEWAY_` prefix):

| Variable                            | Default            | Purpose                        |
| ----------------------------------- | ------------------ | ------------------------------ |
| `LLM_GATEWAY_OPENAI_API_KEY`        | —                  | Enables the OpenAI provider    |
| `LLM_GATEWAY_ANTHROPIC_API_KEY`     | —                  | Enables the Anthropic provider |
| `LLM_GATEWAY_DEFAULT_PROVIDER`      | `openai`           | Provider tried first           |
| `LLM_GATEWAY_REQUEST_TIMEOUT_SECONDS` | `30`             | Per-provider request timeout   |
| `LLM_GATEWAY_ENVIRONMENT`           | `local`            | `local` / `test` / `production` |
| `LLM_GATEWAY_API_KEYS`              | — (auth disabled)  | Comma-separated client API keys for the chat endpoints |
| `LLM_GATEWAY_RATE_LIMIT_REQUESTS`   | `60`               | Requests allowed per key per window |
| `LLM_GATEWAY_RATE_LIMIT_WINDOW_SECONDS` | `60`           | Rate-limit window length, seconds |

## Development

```bash
pytest        # test suite (no network, no keys required)
ruff check .  # lint
mypy src      # strict type checking
```

CI (GitHub Actions) runs lint, type checks, and tests on every push and
pull request.

## Docker

```bash
docker build -t llm-gateway-service .
docker run -p 8000:8000 --env-file .env llm-gateway-service
```

## Roadmap

- Request logging and Prometheus metrics
- A shared (Redis) rate-limit store for multi-instance deployments

## Learning notes

This project was built in deliberate steps; `docs/LEARNING.md` explains what
each step adds and the concepts behind it.

## License

MIT
