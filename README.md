# Metabase Local AI

Minimal Docker setup for running Metabase with Metabot enabled and routing its Anthropic-compatible LLM calls through a small Bun proxy.

## Files

- `docker-compose.yaml` - Metabase, Postgres sample data, setup job, and thinking proxy services.
- `setup/` - Python setup job and sample database dump used to initialize the local Metabase instance.
- `thinking_proxy/` - Bun/TypeScript proxy that Metabase calls as if it were Anthropic.
  - `proxy.ts` - HTTP entrypoint, auth check, logging, local forwarding, OpenAI mode selection.
  - `openai_adapter.ts` - Converts Anthropic `/v1/messages` requests/responses to OpenAI Responses API calls.
  - `anthropic_sse.ts` - Normalizes Anthropic-style SSE streams from local model servers.
  - `request.json` - Captured example Metabot request.

## Thinking Proxy

The proxy listens on `PROXY_HOST:PROXY_PORT` and accepts Metabase requests at `/v1/messages`.

Modes:

- `model_type=local` forwards requests to `TARGET_PROTOCOL://TARGET_HOST:TARGET_PORT`. Useful for connecting Metabase to custom models like llama.cpp or vllm
- `model_type=openai` sends requests to OpenAI using `model_name`, `reasoning_effort`, and `external_api_key`.

`proxy_api_key` must match `MB_LLM_ANTHROPIC_API_KEY` in the Metabase service.

## Run

Set `external_api_key` in `docker-compose.yaml`, then run:

```sh
docker compose up
```

Metabase is available at `http://localhost:3000`.

Default login created by `setup/setup.py`:

- Email: `a@b.com`
- Password: `metabot1`

For local-model mode, change the proxy env vars in `docker-compose.yaml` from `model_type=openai` to `model_type=local` and set the target host/port.
