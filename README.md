# DenDen Store AI Agent (`denden-store-agent`)

Standalone, stateless per-store merchant assistant service for DenDen (`ConversationType.Business`). Built with **FastAPI**, **LangGraph**, **LangChain**, and **Gemini (`gemini-2.5-flash`)**.

## Architecture & Module Map

See [STORE_AGENT_ARCHITECTURE.md](STORE_AGENT_ARCHITECTURE.md) for the full design specification and layer rules:

- `app/main.py` — `create_app()` factory and module-level `app`
- `app/core/` — configuration (`Settings`), logging setup, service-level exceptions
- `app/schemas/` — wire contracts (`StoreAiRespondRequest`/`Response`, `HealthResponse`)
- `app/security/` — pure gateway JWT verification and outbound SSRF URL policy
- `app/integrations/` — `DenDenToolsClient`, streaming image fetcher, and LLM factory
- `app/agent/` — LangGraph turn orchestration, tools, input builder, effects, and mapper
- `app/api/` — FastAPI lifespan-managed HTTP client, auth dependencies, `/health` and `/v1/store-agent/respond` routes

## Boundaries
- **Stateless & credential-free:** Holds **no** PostgreSQL, Redis, Qdrant, or S3 credentials. All catalog searches, product photo inspections, store delivery checks, checkout prep, order tracking, cancellations, and human escalations flow through `DenDen.Api`'s tenant-scoped `/api/internal/store-agent/tools/*` endpoints authenticated by a short-lived HMAC-SHA256 scope JWT.
- **Gateway auth:** Incoming `POST /v1/store-agent/respond` calls from `DenDen.Api` must present a valid HMAC-SHA256 Bearer JWT (`iss="denden-core"`, `aud="denden-store-agent-gateway"`).
- **Zero content logging:** Never logs message text, merchant instructions/FAQs, reply text, or card metadata.
- **PCI-safe checkout:** Asks payment preference in plain natural language (no COD vs Pay-in-Chat choice buttons). COD asks a brief confirmation before placing; Pay in Chat creates a server-authoritative draft so DenDen renders only the `Confirm & Pay` button.

## Local Setup & Running

```zsh
cd /Users/agycli/Desktop/denden-store-agent
cp .env.example .env
# Fill GEMINI_API_KEY and match INTERNAL_SHARED_SECRET with DenDen.Api StoreAiAgent:InternalSharedSecret

uv sync --extra dev
uv run uvicorn app.main:app --host 127.0.0.1 --port 8090
```

## Running Tests

```zsh
uv run pytest
```
