# DenDen Store AI Agent — Target Architecture

> **Status:** Approved design. This file is the **source of truth** for the restructuring of the
> `denden-store-agent` service. Implement it exactly as written. If something here conflicts with
> the code, this document wins; if something here is ambiguous, stop and ask instead of guessing.

---

## 0. Scope and goals

### 0.1 What this document covers

The standalone Python service at `/Users/agycli/Desktop/denden-store-agent` (FastAPI + LangGraph +
LangChain + `langchain-google-genai`). It answers `POST /v1/store-agent/respond` calls from
DenDen Core (`DenDen.Api`) and runs a bounded tool-calling agent loop against Gemini.

### 0.2 What this restructuring is

A **behavior-preserving restructuring** of the current flat `app/` package into cohesive layers.
The current code works and passes its tests (9 tests, verified live against real Gemini). The
problem is structure, not behavior:

| Current file | Lines | Problem |
|---|---|---|
| `app/graph.py` | 427 | Mixes 10 tool definitions, agent state, input building (incl. image download), LLM node, tool execution, side-effect harvesting, routing, graph wiring, timeout handling, and response mapping in one closure-heavy function. Nothing is testable in isolation. |
| `app/security.py` | 83 | Mixes FastAPI auth dependency (HTTP concern) with pure JWT logic and an unrelated SSRF URL policy. |
| `app/main.py` | 71 | Mixes logging setup, app construction, health route, respond route, and error mapping. |
| `app/media.py` | 55 | Two code paths: the injected-client path downloads the full body **before** checking the byte cap (no streaming cap). |
| `app/tools_client.py` | 175 | Fine internally, but creates a new `httpx.AsyncClient` per call when no client is injected (production path never injects one). |
| `tests/conftest.py` | 128 | Test fakes + factories living in `conftest.py` and imported directly as a module (`from tests.conftest import ...`). |

### 0.3 Non-goals (do NOT do these in this phase)

- Do **not** change the HTTP wire contract with DenDen Core (paths, JSON field names, status codes,
  error `detail` codes). DenDen Core (`HttpStoreAiAgentClient`) is not touched in this phase.
- Do **not** change the internal tool contract (`/api/internal/store-agent/tools/*`, camelCase bodies).
- Do **not** rename the 10 LLM tools or change their docstrings (the docstrings are LLM-facing
  tool descriptions and the system prompt references the tool names).
- Do **not** change the system prompt text.
- Do **not** add a database, cache, queue, Redis, Qdrant, S3, or any persistent state. The service
  stays **stateless and credential-free** (it only holds `GEMINI_API_KEY` and `INTERNAL_SHARED_SECRET`).
- Do **not** add new runtime dependencies. Allowed set = current `pyproject.toml`.
- Do **not** introduce DI containers, repository patterns, abstract base classes for single
  implementations, or plugin registries. Plain functions, small dataclasses, and explicit
  parameters only.
- Do **not** fix the product issues listed in §12 (they are tracked separately).

### 0.4 Deliberate behavior changes (the ONLY ones allowed)

| # | Change | Reason |
|---|---|---|
| C1 | One shared `httpx.AsyncClient` per process, created in the FastAPI lifespan and passed explicitly to the tools client and image fetcher. | Connection reuse; removes the per-call client branch. |
| C2 | Image fetcher always uses streaming download with the byte cap enforced while streaming (single code path). | The injected-client path currently buffers the whole body before checking the cap. |
| C3 | `temperature` is no longer hard-coded to `0.2`. New optional setting `LLM_TEMPERATURE` (default unset → not passed to the model). | `gemini-2.5-flash` ignores it and emits a `UserWarning` on every call (observed in live logs). |
| C4 | Logging configuration moves from import-time `basicConfig` in `main.py` into `configure_logging()` called by `create_app()`. | No side effects at import time; testable app factory. |
| C5 | `pyproject.toml` gets explicit setuptools package discovery (`include = ["app*"]`), and `uv.lock` is committed. | Reproducible installs; prevents `tests` from being packaged. |

Everything else must behave byte-for-byte the same from DenDen Core's point of view.

---

## 1. Runtime context (what exists around this service)

```mermaid
flowchart LR
    subgraph Core["DenDen Core (.NET, unchanged)"]
        W["StoreAiAgentWorker / Orchestrator"]
        T["Internal tool endpoints<br/>/api/internal/store-agent/tools/*"]
    end
    subgraph Agent["denden-store-agent (this service)"]
        R["POST /v1/store-agent/respond"]
        L["LangGraph agent loop"]
    end
    G["Google Gemini API"]
    S3["Object storage<br/>(signed image URLs)"]

    W -- "gateway JWT (aud=denden-store-agent-gateway)<br/>snake_case JSON" --> R
    R --> L
    L -- "generateContent" --> G
    L -- "scope JWT (aud=denden-store-agent-tools)<br/>camelCase JSON" --> T
    L -- "GET signed URL (allowlisted host, byte cap)" --> S3
    R -- "reply_text, product_card_ids,<br/>payment_prompt_order_id, escalated, usage" --> W
```

- DenDen Core persists every bot message, emits SignalR events, enforces quotas, mints both JWTs,
  and owns all business rules (pricing, fees, cancellation eligibility, tenant isolation).
- This service **never** persists anything and **never** talks to a database or storage with
  credentials. It only: authenticates the gateway call, builds the prompt, runs the loop, calls
  scoped tools, downloads allowlisted signed images, and returns a structured result.

---

## 2. Target directory and file structure

```text
denden-store-agent/
├── STORE_AGENT_ARCHITECTURE.md          # This document (source of truth)
├── README.md                            # Setup/run/test instructions (update paths in §10 step 9)
├── pyproject.toml                       # Deps + pytest config + explicit package discovery (C5)
├── uv.lock                              # Committed lockfile (C5)
├── Dockerfile                           # Unchanged command: uvicorn app.main:app
├── .env.example                         # + LLM_TEMPERATURE (commented out) (C3)
├── .gitignore                           # Unchanged
│
├── app/
│   ├── __init__.py                      # Empty
│   ├── main.py                          # create_app() factory + module-level `app`
│   │
│   ├── core/                            # Cross-cutting, framework-free basics
│   │   ├── __init__.py
│   │   ├── config.py                    # Settings (pydantic-settings) + get_settings()
│   │   ├── logging.py                   # configure_logging(), LOGGER_NAME, get_logger()
│   │   └── errors.py                    # Service-level exceptions (LlmUnconfiguredError, AgentTimeoutError)
│   │
│   ├── schemas/                         # Wire contract with DenDen Core (pydantic only)
│   │   ├── __init__.py
│   │   ├── respond.py                   # StoreAiRespondRequest/Response + nested models
│   │   └── health.py                    # HealthResponse
│   │
│   ├── security/                        # Pure security logic (NO FastAPI imports)
│   │   ├── __init__.py
│   │   ├── gateway_token.py             # derive_hmac_key(), decode_gateway_token(), constants
│   │   └── url_policy.py                # validate_safe_url() (SSRF allowlist policy)
│   │
│   ├── integrations/                    # Outbound I/O adapters (NO FastAPI, NO LangGraph)
│   │   ├── __init__.py
│   │   ├── denden_tools/
│   │   │   ├── __init__.py
│   │   │   ├── client.py                # DenDenToolsClient (9 scoped endpoint methods)
│   │   │   └── errors.py                # DenDenToolsError
│   │   ├── media/
│   │   │   ├── __init__.py
│   │   │   └── image_fetcher.py         # fetch_image_data_uri() (streaming, capped, allowlisted)
│   │   └── llm/
│   │       ├── __init__.py
│   │       └── factory.py               # build_chat_model(settings) -> BaseChatModel
│   │
│   ├── agent/                           # The agent use case (LangGraph/LangChain allowed, NO FastAPI)
│   │   ├── __init__.py
│   │   ├── service.py                   # run_store_agent_turn() — the single use-case entrypoint
│   │   ├── runtime.py                   # AgentRuntime dataclass (per-turn dependencies)
│   │   ├── state.py                     # AgentState TypedDict + initial_state()
│   │   ├── prompts.py                   # build_system_prompt() (moved verbatim)
│   │   ├── tools.py                     # build_agent_tools() + OrderLineItemArg + client-order-id helpers
│   │   ├── input_builder.py             # build_input_messages(): request thread -> LangChain messages
│   │   ├── tool_effects.py              # TurnEffects + apply_tool_result() (pure side-effect harvesting)
│   │   ├── nodes.py                     # agent_node, tools_node, finalize_node, route_after_agent
│   │   ├── graph.py                     # build_agent_graph(runtime) -> compiled StateGraph
│   │   ├── output_mapper.py             # map_final_state(): final state -> StoreAiRespondResponse
│   │   └── message_utils.py             # extract_text(), extract_usage()
│   │
│   └── api/                             # HTTP delivery layer (the ONLY layer importing FastAPI)
│       ├── __init__.py
│       ├── dependencies.py              # require_gateway_token, get_http_client, get_chat_model_or_503
│       ├── lifespan.py                  # lifespan(): create/close shared httpx.AsyncClient
│       └── routes/
│           ├── __init__.py
│           ├── health.py                # GET /health
│           └── respond.py               # POST /v1/store-agent/respond
│
└── tests/
    ├── __init__.py
    ├── conftest.py                      # pytest fixtures ONLY (thin; delegates to tests/support)
    ├── support/
    │   ├── __init__.py
    │   ├── constants.py                 # SHARED_SECRET, TOOLS_BASE_URL
    │   ├── factories.py                 # make_settings(), make_gateway_token(), make_respond_request()
    │   └── fakes.py                     # ScriptedChatModel
    ├── unit/
    │   ├── __init__.py
    │   ├── security/
    │   │   ├── __init__.py
    │   │   ├── test_gateway_token.py
    │   │   └── test_url_policy.py
    │   ├── integrations/
    │   │   ├── __init__.py
    │   │   ├── test_denden_tools_client.py
    │   │   ├── test_image_fetcher.py
    │   │   └── test_llm_factory.py
    │   └── agent/
    │       ├── __init__.py
    │       ├── test_prompts.py
    │       ├── test_input_builder.py
    │       ├── test_tool_effects.py
    │       └── test_output_mapper.py
    ├── flows/
    │   ├── __init__.py
    │   └── test_agent_flows.py          # The 6 existing end-to-end loop tests (moved)
    ├── api/
    │   ├── __init__.py
    │   └── test_routes.py               # Health, auth, 503/504 mapping through the real app
    └── architecture/
        ├── __init__.py
        └── test_import_boundaries.py    # Enforces the dependency rules in §3
```

Files that **must not exist** after the restructuring: `app/config.py`, `app/graph.py`, `app/llm.py`,
`app/media.py`, `app/prompts.py`, `app/schemas.py`, `app/security.py`, `app/tools_client.py`,
`tests/test_agent_flows.py`, `tests/test_security.py`. No re-export shims, no compatibility aliases.

---

## 3. Layers and dependency rules

```mermaid
flowchart TD
    main["app/main.py"] --> api
    api["app/api"] --> agent
    api --> integrations
    api --> security
    api --> schemas
    api --> core
    agent["app/agent"] --> integrations
    agent --> schemas
    agent --> core
    integrations["app/integrations"] --> security
    integrations --> core
    security["app/security"] --> core
    schemas["app/schemas"]
    core["app/core"]
```

### 3.1 Allowed imports (enforced by `tests/architecture/test_import_boundaries.py`)

| Package | May import from `app.*` | May import third-party | Must NOT import |
|---|---|---|---|
| `app.core` | `app.core` | `pydantic`, `pydantic_settings`, stdlib | anything else in `app`, `fastapi`, `langchain*`, `langgraph`, `httpx` |
| `app.schemas` | — (nothing from `app`) | `pydantic`, stdlib | everything else |
| `app.security` | `app.core` | `jwt` (PyJWT), stdlib | `fastapi`, `httpx`, `langchain*`, `langgraph`, `app.api`, `app.agent`, `app.integrations` |
| `app.integrations` | `app.core`, `app.security` | `httpx`, `langchain_core`, `langchain_google_genai`, stdlib | `fastapi`, `langgraph`, `app.api`, `app.agent`, `app.schemas` |
| `app.agent` | `app.core`, `app.schemas`, `app.integrations` | `langchain_core`, `langgraph`, `httpx` (type hints / passing the client), `pydantic`, stdlib | `fastapi`, `starlette`, `app.api`, `app.security` |
| `app.api` | all of the above | `fastapi`, `httpx` | — |
| `app.main` | `app.api`, `app.core` | `fastapi` | — |

Within `app.integrations`, sub-packages do not import each other (`denden_tools`, `media`, `llm`
are independent). Within `app.agent`, the internal order is:
`message_utils`, `state`, `prompts`, `tool_effects` (leaf modules) → `runtime`, `tools`,
`input_builder`, `output_mapper` → `nodes` → `graph` → `service`. No module imports one to its right.

### 3.2 Why these boundaries

- **`security` is pure** so JWT and URL-policy rules are unit-tested without HTTP.
- **`integrations` knows nothing about the agent**: the tools client is a thin typed HTTP adapter;
  the image fetcher is a generic safe downloader; the LLM factory just builds a `BaseChatModel`.
- **`agent` knows nothing about HTTP delivery**: it receives a request model, a chat model, settings,
  and an `httpx.AsyncClient`, and returns a response model or raises `AgentTimeoutError`.
- **`api` is the only translation point** between HTTP and the use case (status codes, `detail` codes).

---

## 4. Module specifications

Each subsection gives: responsibility, public API (exact names/signatures), source of the code
(where to move it from), and rules. "Move verbatim" means copy the logic unchanged except for
import paths and the explicitly listed adjustments.

### 4.1 `app/main.py`

**Responsibility:** Build the FastAPI application. Nothing else.

```python
def create_app() -> FastAPI: ...
app = create_app()   # module-level, used by `uvicorn app.main:app` (Dockerfile/README unchanged)
```

`create_app()` must, in order:
1. Call `configure_logging()` (from `app.core.logging`).
2. Construct `FastAPI(title="DenDen Store AI Agent", version="0.1.0", lifespan=lifespan)`.
3. `include_router(health.router)` and `include_router(respond.router)`.

Rules: no route functions, no business logic, no `logging.basicConfig` at import time.

### 4.2 `app/core/config.py`

**Responsibility:** All configuration. Move `Settings` and `get_settings()` from `app/config.py`
verbatim, plus one new field:

```python
llm_temperature: float | None = Field(default=None, ge=0.0, le=2.0)   # C3
```

Existing fields stay with identical names, defaults, and bounds: `llm_provider="gemini"`,
`gemini_api_key=""`, `gemini_model="gemini-2.5-flash"`, `internal_shared_secret=""`,
`allowed_image_hosts="127.0.0.1,localhost"`, `internal_tools_allowed_hosts="127.0.0.1,localhost"`,
`max_image_bytes` (5 242 880, 1024..20 971 520), `max_tool_steps` (5, 1..12),
`agent_timeout_seconds` (25.0, 5..120), `tool_http_timeout_seconds` (10.0, 1..60), and the methods
`allowed_image_host_set()` / `allowed_tools_host_set()`. `model_config` keeps `env_file=".env"`,
`extra="ignore"`.

Rule: configuration is read **only** through `Settings`. No `os.environ` access anywhere else.

### 4.3 `app/core/logging.py`

```python
LOGGER_NAME = "denden_store_agent"
def configure_logging() -> None: ...          # basicConfig(INFO, "%(asctime)s %(levelname)s %(name)s %(message)s")
                                              # + logging.getLogger("httpx").setLevel(WARNING)
def get_logger() -> logging.Logger: ...       # logging.getLogger(LOGGER_NAME)
```

Move the two logging statements from `app/main.py`. Every module that logs uses `get_logger()`.
`configure_logging()` must be idempotent (safe if `create_app()` runs more than once in tests).

### 4.4 `app/core/errors.py`

```python
class StoreAgentError(Exception): """Base for expected service-level failures."""
class LlmUnconfiguredError(StoreAgentError): """LLM provider/key missing or unsupported."""
class AgentTimeoutError(StoreAgentError): """Agent turn exceeded agent_timeout_seconds."""
```

These are the only custom service exceptions. `DenDenToolsError` stays in its integration package
(it never crosses into `api`; tool failures are fed back to the model as tool results).

### 4.5 `app/schemas/respond.py` and `app/schemas/health.py`

**`respond.py`:** move all models from `app/schemas.py` verbatim (field names, types, defaults,
`Literal["customer_message", "payment_succeeded"]`): `StoreAiStoreProfile`,
`StoreAiProductCardBrief`, `StoreAiThreadMessage`, `StoreAiPaymentEvent`, `StoreAiRespondRequest`,
`StoreAiTokenUsage`, `StoreAiRespondResponse`.

**`health.py`:** new model formalizing today's dict:

```python
class HealthResponse(BaseModel):
    status: Literal["ok"]
    provider: str
    model: str
    configured: bool
```

Rules: snake_case field names are the wire contract with DenDen Core (`SnakeCaseLower`). Never
rename. Schemas contain no logic beyond pydantic validation.

### 4.6 `app/security/gateway_token.py`

**Responsibility:** Pure verification of the inbound gateway JWT.

```python
GATEWAY_ISSUER = "denden-core"
GATEWAY_AUDIENCE = "denden-store-agent-gateway"

class GatewayTokenError(Exception): """Token missing, malformed, expired, wrong iss/aud, or bad signature."""

def derive_hmac_key(shared_secret: str) -> bytes: ...            # moved verbatim (ValueError if < 32 chars)
def decode_gateway_token(token: str, shared_secret: str) -> dict: ...
```

`decode_gateway_token` = the `jwt.decode(...)` call from `verify_gateway_token` (HS256, issuer,
audience, `require=["exp","iss","aud"]`, `leeway=5`), raising `GatewayTokenError` on any
`jwt.PyJWTError`. It logs `"Rejected gateway token (%s)."` with the exception **type name only**.
The FastAPI-specific parts (bearer extraction, `HTTPException`) move to `app/api/dependencies.py`.

### 4.7 `app/security/url_policy.py`

Move `validate_safe_url(raw_url, allowed_hosts) -> str` verbatim (allowlist; http/https only;
non-loopback must be https; private/link-local/reserved/multicast IP literals rejected; raises
`ValueError`). Used by both integration adapters before any outbound request.

### 4.8 `app/integrations/denden_tools/`

**`errors.py`:** move `DenDenToolsError(status_code, code, message)` verbatim.

**`client.py`:** move `DenDenToolsClient` with these exact adjustments:
- Constructor becomes
  `__init__(self, base_url: str, scope_token: str, allowed_hosts: set[str], http_client: httpx.AsyncClient, timeout_seconds: float = 10.0)`.
  `http_client` is **required** (C1). Delete the internal `async with httpx.AsyncClient(...)` branch.
- `_request` keeps: URL `f"{base}/api/internal/store-agent/tools{path}"`, `None`-param stripping,
  `follow_redirects=False`, per-request `timeout`, error parsing (`code` ← `code` | `title` |
  `http_{status}`, `message` ← `detail`), `{}` for empty bodies.
- Public methods unchanged (names, params, camelCase payloads): `search_catalog`,
  `get_product_details`, `get_store_info`, `get_checkout_context`, `confirm_cod_order`,
  `prepare_payment_prompt`, `list_customer_orders`, `cancel_order`, `escalate_to_human`.
- Return type stays `dict[str, Any]`. Do **not** introduce response models: the payloads are passed
  straight to the model as JSON tool results, and DenDen Core owns their shape.

Rule: never log the scope token, request bodies, or response bodies.

### 4.9 `app/integrations/media/image_fetcher.py`

```python
ALLOWED_IMAGE_MIME_TYPES = frozenset({"image/png", "image/jpeg", "image/webp"})

async def fetch_image_data_uri(
    url: str,
    allowed_hosts: set[str],
    max_bytes: int,
    http_client: httpx.AsyncClient,
    timeout_seconds: float = 10.0,
) -> str | None: ...
```

Behavior (C2 — single path): `validate_safe_url` → `http_client.stream("GET", url,
follow_redirects=False, timeout=timeout_seconds)` → reject non-200 → reject MIME outside the
allowlist → accumulate chunks, return `None` as soon as `len(buf) > max_bytes` → return
`data:{mime};base64,...`. Any `httpx.HTTPError` → log type name only → `None`. Never log the URL
(signed URLs are credentials). Never raise to callers.

### 4.10 `app/integrations/llm/factory.py`

```python
def build_chat_model(settings: Settings) -> BaseChatModel: ...
```

Move from `app/llm.py` with these adjustments: raise `LlmUnconfiguredError` (not `ValueError`) when
the provider is `gemini` and `gemini_api_key` is empty, or when the provider is unsupported. Build
`ChatGoogleGenerativeAI(model=settings.gemini_model, google_api_key=settings.gemini_api_key)` and
pass `temperature=settings.llm_temperature` **only if it is not `None`** (C3). This is the single
place where a provider is selected; the agent only ever sees `BaseChatModel`.

### 4.11 `app/agent/runtime.py`

**Responsibility:** One immutable bundle of per-turn dependencies, replacing the closures in today's
`run_store_agent_turn`.

```python
@dataclass(frozen=True, slots=True)
class AgentRuntime:
    request: StoreAiRespondRequest
    settings: Settings
    model: BaseChatModel                 # un-tooled model (used when step budget is exhausted / finalize)
    model_with_tools: Runnable           # model.bind_tools(tool_list)
    tools_by_name: Mapping[str, BaseTool]
    http_client: httpx.AsyncClient
    allowed_image_hosts: frozenset[str]
```

No methods besides construction. Built only by `service.run_store_agent_turn`.

### 4.12 `app/agent/state.py`

Move `AgentState` verbatim (`messages` with `add_messages`, `recommended_product_ids` with
`operator.add`, `payment_prompt_order_id`, `escalated`, `tool_steps`, `input_tokens`,
`output_tokens`) and add:

```python
def initial_state() -> AgentState: ...   # the dict literal currently inlined in run_store_agent_turn
```

### 4.13 `app/agent/prompts.py`

Move `build_system_prompt(store, trigger_kind, payment_event) -> str` from `app/prompts.py`
**verbatim, character for character**. It is the only place prompt text lives.

### 4.14 `app/agent/tools.py`

**Responsibility:** Define the LLM-facing tools bound to one turn.

```python
class OrderLineItemArg(BaseModel): ...                      # moved verbatim
def cod_client_order_id(trigger_id: UUID, shipping_address_id: str) -> str: ...
def pay_client_order_id(trigger_id: UUID) -> str: ...
def build_agent_tools(tools_client: DenDenToolsClient, trigger_id: UUID) -> list[BaseTool]: ...
```

- The two id helpers contain today's exact formulas:
  `uuid5(NAMESPACE_URL, f"{trigger_id}:cod:{shipping_address_id}")` and
  `uuid5(NAMESPACE_URL, f"{trigger_id}:pay")`. They keep tool calls idempotent per trigger.
- `build_agent_tools` returns the 10 `@tool` functions in this exact order with unchanged names,
  parameters, defaults, and docstrings: `search_catalog`, `get_product_details`, `get_store_info`,
  `get_checkout_context`, `confirm_cod_order`, `prepare_payment_prompt`, `list_customer_orders`,
  `cancel_order`, `escalate_to_human`, `attach_product_cards`.
- `attach_product_cards` stays local (no HTTP): dedupe, strip, cap at 5, return
  `{"attachedProductIds": [...]}`.
- Tools only translate arguments and call the client. No state mutation, no logging of arguments.

### 4.15 `app/agent/input_builder.py`

```python
async def build_input_messages(runtime: AgentRuntime) -> list[BaseMessage]: ...
```

Move the body of today's `prepare_input` node verbatim: system prompt first; customer messages with
`[referenced_product_id=...]` / `[chat_image_id=...]` meta notes (or `"(attachment)"`); customer
images inlined as `image_url` data-URI blocks via `fetch_image_data_uri` (falls back to text if the
download returns `None`); `store_bot`/`store_owner` history as `AIMessage` (owner prefixed
`"[Owner] "`, product cards summarized as `"[product_card: {name}]"`); and for
`payment_succeeded` triggers, the trailing `[SYSTEM_EVENT]` `HumanMessage`.

### 4.16 `app/agent/tool_effects.py`

**Responsibility:** Pure, synchronous extraction of turn outcomes from tool results — the part of
today's `tools_node` that is currently untestable.

```python
MAX_INSPECTED_PRODUCT_IMAGES = 2

@dataclass(slots=True)
class TurnEffects:
    added_product_ids: list[str]
    payment_prompt_order_id: str | None
    escalated: bool
    product_images_to_inspect: list[tuple[str, str]]   # (product_id, signed_url)

def apply_tool_result(effects: TurnEffects, tool_name: str, args: dict, result: Any) -> None: ...
```

Rules moved verbatim: `attach_product_cards` → extend `added_product_ids`;
`prepare_payment_prompt` with `orderId` → set `payment_prompt_order_id`; `escalate_to_human` with
`handlingMode == "human"` → `escalated = True`; `get_product_details` with
`include_image_urls` truthy → append up to 2 `signedDownloadUrl`s. Non-dict results are ignored.
No I/O, no logging.

### 4.17 `app/agent/message_utils.py`

Move `_extract_text` and `_extract_usage` as public `extract_text(content) -> str` and
`extract_usage(msg: AIMessage) -> tuple[int, int]`. Pure functions.

### 4.18 `app/agent/nodes.py`

**Responsibility:** The four graph callables. Each takes `(state, runtime)`; `graph.py` binds
`runtime` with `functools.partial`.

```python
async def prepare_input_node(state: AgentState, runtime: AgentRuntime) -> dict: ...
async def agent_node(state: AgentState, runtime: AgentRuntime) -> dict: ...
async def tools_node(state: AgentState, runtime: AgentRuntime) -> dict: ...
async def finalize_node(state: AgentState, runtime: AgentRuntime) -> dict: ...
def route_after_agent(state: AgentState, runtime: AgentRuntime) -> Literal["tools", "finalize"]: ...
```

- `prepare_input_node`: `{"messages": await build_input_messages(runtime)}`.
- `agent_node`: unchanged logic — use `runtime.model` when `tool_steps >= max_tool_steps`, else
  `runtime.model_with_tools`; accumulate usage via `extract_usage`.
- `tools_node`: for each tool call — unknown tool → `{"error": "unknown_tool", ...}`;
  `DenDenToolsError` → `{"error": code, "status": status_code, "message": message}`; any other
  exception → `{"error": "tool_execution_failed", "message": type(exc).__name__}`; feed each result
  to `apply_tool_result`; emit one `ToolMessage` per call (JSON, `ensure_ascii=False`); then, if
  `product_images_to_inspect` is non-empty, download (via `fetch_image_data_uri`) and append one
  multimodal `HumanMessage` exactly as today. Return the state delta with `tool_steps + 1`.
- `finalize_node`: unchanged logic from commit `5ee2727` — if the last `AIMessage` has no text,
  invoke `runtime.model` once with the "Do not call any more tools…" instruction and add usage.
- `route_after_agent`: `"tools"` if the last message has tool calls and
  `tool_steps < max_tool_steps`, else `"finalize"`.

### 4.19 `app/agent/graph.py`

```python
def build_agent_graph(runtime: AgentRuntime) -> CompiledStateGraph: ...
```

Wiring only (identical topology to today):
`START → prepare_input → agent → (route_after_agent) → tools → agent … → finalize → END`.
No business rules in this file.

### 4.20 `app/agent/output_mapper.py`

```python
def map_final_state(final_state: AgentState) -> StoreAiRespondResponse: ...
```

Moved verbatim from the tail of `run_store_agent_turn`: last non-empty `AIMessage` text (else
`None`); `recommended_product_ids` parsed as UUIDs, invalid skipped, deduped in order, capped at 5;
`payment_prompt_order_id` parsed (invalid → `None`); `escalated`; `StoreAiTokenUsage`.

### 4.21 `app/agent/service.py`

**Responsibility:** The single use-case entrypoint and the only public symbol of `app.agent`.

```python
async def run_store_agent_turn(
    request: StoreAiRespondRequest,
    model: BaseChatModel,
    settings: Settings,
    http_client: httpx.AsyncClient,
) -> StoreAiRespondResponse: ...
```

Steps:
1. `tools_client = DenDenToolsClient(request.internal_tools_base_url, request.scope_token,
   settings.allowed_tools_host_set(), http_client, settings.tool_http_timeout_seconds)`.
2. `tool_list = build_agent_tools(tools_client, request.trigger_id)`.
3. Build `AgentRuntime` (`model_with_tools = model.bind_tools(tool_list)`).
4. `compiled = build_agent_graph(runtime)`.
5. `final_state = await asyncio.wait_for(compiled.ainvoke(initial_state()), settings.agent_timeout_seconds)`;
   translate `asyncio.TimeoutError` into `AgentTimeoutError`.
6. `return map_final_state(final_state)`.

Note: `http_client` is now **required** (was optional). `validate_safe_url` failing on the tools
base URL raises `ValueError` from the client constructor — let it propagate (DenDen Core never
sends a non-allowlisted base URL; a 500 is the correct signal of misconfiguration).

### 4.22 `app/api/lifespan.py`

```python
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]: ...
```

Creates `httpx.AsyncClient(follow_redirects=False)` on `app.state.http_client`, yields, then
`await aclose()`. Per-request timeouts are passed by callers; the client has no global base URL.

### 4.23 `app/api/dependencies.py`

```python
def require_gateway_token(credentials = Depends(HTTPBearer(auto_error=False)),
                          settings: Settings = Depends(get_settings)) -> dict: ...
def get_http_client(request: Request) -> httpx.AsyncClient: ...
def get_chat_model_or_503(settings: Settings = Depends(get_settings)) -> BaseChatModel: ...
```

Exact HTTP mapping (must match today):

| Condition | Status | `detail` |
|---|---|---|
| `internal_shared_secret` missing or < 32 chars | 503 | `store_ai_unconfigured` |
| Missing/non-Bearer credentials | 401 | `invalid_gateway_token` |
| `GatewayTokenError` | 401 | `invalid_gateway_token` |
| `LlmUnconfiguredError` from `build_chat_model` | 503 | `llm_unconfigured` (log `"LLM provider misconfigured (%s)."` with type name) |

Dependency order on the respond route must stay: gateway auth **before** model construction
(an unauthenticated caller must get 401, never 503 `llm_unconfigured`).

### 4.24 `app/api/routes/health.py`

`router = APIRouter()`; `GET /health` → `HealthResponse(status="ok", provider=settings.llm_provider,
model=settings.gemini_model, configured=len(settings.internal_shared_secret) >= 32)`. Public, no auth.

### 4.25 `app/api/routes/respond.py`

`router = APIRouter()`; `POST /v1/store-agent/respond`, `response_model=StoreAiRespondResponse`.
Parameters (in this order): `request: StoreAiRespondRequest`,
`_claims: dict = Depends(require_gateway_token)`, `model = Depends(get_chat_model_or_503)`,
`settings = Depends(get_settings)`, `http_client = Depends(get_http_client)`.

Body: call `run_store_agent_turn(...)`; on success log the existing metadata-only line
(`"Processed store=%s conv=%s trigger=%s kind=%s cards=%d payment_prompt=%s escalated=%s"`) and
return the result; on `AgentTimeoutError` log the existing warning
(`"Store agent timed out store=%s conv=%s trigger=%s"`) and raise `HTTPException(504,
"store_ai_timeout")`. No other logic.

---

## 5. Communication and data flow

### 5.1 One respond call

```mermaid
sequenceDiagram
    participant Core as DenDen.Api
    participant Route as api/routes/respond.py
    participant Dep as api/dependencies.py
    participant Svc as agent/service.py
    participant Graph as agent/graph.py + nodes.py
    participant Tools as integrations/denden_tools/client.py
    participant Img as integrations/media/image_fetcher.py
    participant LLM as BaseChatModel (Gemini)

    Core->>Route: POST /v1/store-agent/respond (gateway JWT, snake_case JSON)
    Route->>Dep: require_gateway_token (security/gateway_token.py)
    Dep-->>Route: claims | 401/503
    Route->>Dep: get_chat_model_or_503 (integrations/llm/factory.py)
    Route->>Svc: run_store_agent_turn(request, model, settings, http_client)
    Svc->>Graph: build_agent_graph(runtime).ainvoke(initial_state()) within timeout
    Graph->>Img: prepare_input: customer images -> data URIs
    loop until no tool calls or max_tool_steps
        Graph->>LLM: agent_node (model_with_tools)
        LLM-->>Graph: AIMessage (+ tool_calls)
        Graph->>Tools: tools_node -> scoped tool HTTP calls (scope JWT)
        Tools-->>Graph: dict results / DenDenToolsError -> error dict
        Graph->>Graph: apply_tool_result -> TurnEffects
        Graph->>Img: optional product photo inspection
    end
    Graph->>LLM: finalize_node (only if no text yet)
    Graph-->>Svc: final AgentState
    Svc-->>Route: map_final_state -> StoreAiRespondResponse
    Route-->>Core: 200 JSON | 504 store_ai_timeout
```

### 5.2 Communication rules

1. **Inbound:** only DenDen Core calls this service, only via `POST /v1/store-agent/respond`
   with a gateway JWT. `/health` is the only unauthenticated route.
2. **Outbound to DenDen Core:** only through `DenDenToolsClient`, only to
   `request.internal_tools_base_url` after `validate_safe_url` against
   `INTERNAL_TOOLS_ALLOWED_HOSTS`, only with `request.scope_token` (never minted or modified here).
3. **Outbound to storage:** only through `fetch_image_data_uri`, only to hosts in
   `ALLOWED_IMAGE_HOSTS`, streaming with `MAX_IMAGE_BYTES`, MIME allowlist, no redirects.
4. **Outbound to Gemini:** only through the `BaseChatModel` produced by `build_chat_model`.
5. **Between layers:** plain function calls with explicit arguments. No globals, no singletons
   other than `get_settings()` (lru-cached) and `app.state.http_client` (lifespan-owned).
6. **Tool failures never fail the turn:** they become JSON tool results so the model can react
   (e.g. `paid_order_requires_owner_refund` → escalate). Only the timeout and misconfiguration
   surface as HTTP errors.

---

## 6. Where things live (quick reference)

| Concern | Location |
|---|---|
| App construction | `app/main.py` |
| HTTP routes | `app/api/routes/*.py` |
| HTTP auth, DI, error→status mapping | `app/api/dependencies.py`, `app/api/routes/respond.py` |
| Process resources (shared HTTP client) | `app/api/lifespan.py` |
| Configuration | `app/core/config.py` |
| Logging setup | `app/core/logging.py` |
| Service exceptions | `app/core/errors.py` |
| Wire schemas (DenDen ⇄ agent) | `app/schemas/*.py` |
| JWT verification / SSRF policy | `app/security/*.py` |
| DenDen internal tools HTTP adapter | `app/integrations/denden_tools/` |
| Signed image download | `app/integrations/media/image_fetcher.py` |
| LLM provider selection | `app/integrations/llm/factory.py` |
| Use-case orchestration ("business logic" of this service) | `app/agent/service.py` |
| Prompt text | `app/agent/prompts.py` |
| LLM tool definitions | `app/agent/tools.py` |
| Agent loop steps / wiring | `app/agent/nodes.py`, `app/agent/graph.py` |
| Turn outcome rules (cards, payment prompt, escalation, image inspection) | `app/agent/tool_effects.py` |
| Response assembly | `app/agent/output_mapper.py` |
| Test fakes / factories | `tests/support/` |

**Commerce business rules** (pricing, fees, cancellation eligibility, tenant isolation, quotas,
persistence) live in **DenDen Core**, never here. This service only decides *which* tool to call
and *what* to say.

---

## 7. Conventions (mandatory)

### 7.1 Code

- Python 3.12/3.13 (`requires-python = ">=3.12,<3.14"`), full type hints on every public function,
  `from __future__` not required.
- Async all the way for I/O. No blocking calls (`requests`, `time.sleep`) anywhere.
- One responsibility per module; target ≤ 200 lines per file (hard review flag above 250).
- Public names have no leading underscore; module-private helpers do.
- Constants in `UPPER_SNAKE_CASE` at module top (e.g. `MAX_INSPECTED_PRODUCT_IMAGES`).
- No mutable module-level state. No `global`.
- No new third-party dependencies.
- `__init__.py` files stay empty (no re-exports). Import from the defining module.

### 7.2 Privacy and logging (non-negotiable, mirrors DenDen `AGENTS.md`)

Never log: customer/bot message text, merchant instructions/FAQ, reply text, prompts, tool
arguments or results, signed URLs, scope tokens, gateway tokens, `GEMINI_API_KEY`, card metadata.
Allowed log fields: store id, conversation id, trigger id, trigger kind, counts, booleans,
exception **type names**, HTTP status codes. Card data never reaches the model (tools return only
brand/last4/flags — enforced by DenDen Core).

### 7.3 Contracts

- Inbound/outbound wire models: snake_case (`app/schemas`). Internal tool payloads: camelCase
  (built only inside `DenDenToolsClient`).
- HTTP `detail` codes are part of the contract: `invalid_gateway_token`, `store_ai_unconfigured`,
  `llm_unconfigured`, `store_ai_timeout`.
- Tool names and docstrings are part of the model contract (§4.14).

### 7.4 Errors

- Expected service failures → `app.core.errors` exceptions → mapped to HTTP only in `app/api`.
- Integration failures inside the loop → converted to JSON tool results in `tools_node`.
- Do not catch-and-swallow outside these two places (except `fetch_image_data_uri`, which returns
  `None` by design).

---

## 8. Testing architecture

All tests run offline: Gemini is replaced by `ScriptedChatModel`; HTTP by `respx`. No network,
no real secrets. `pytest-asyncio` in auto mode with `asyncio_default_fixture_loop_scope = "function"`.

### 8.1 Support package (`tests/support/`)

- `constants.py`: `SHARED_SECRET = "test-shared-secret-at-least-32-characters-long"`,
  `TOOLS_BASE_URL = "http://127.0.0.1:5027"`.
- `factories.py`: `make_settings(**overrides)`, `make_gateway_token(...)`,
  `make_respond_request(...)` — moved verbatim from `tests/conftest.py`.
- `fakes.py`: `ScriptedChatModel` — moved verbatim.
- `tests/conftest.py`: only pytest fixtures (e.g. `settings`, `http_client` yielding an
  `httpx.AsyncClient`, `app_client` yielding `TestClient(create_app())` inside a `with` block with
  `dependency_overrides[get_settings]` applied). Tests import helpers from `tests.support.*`,
  never from `tests.conftest`.

### 8.2 Test inventory

| File | Tests (minimum) | Origin |
|---|---|---|
| `flows/test_agent_flows.py` | the 6 existing tests, unchanged assertions; pass `http_client=http` (now required) | moved from `tests/test_agent_flows.py` |
| `api/test_routes.py` | `test_gateway_auth_rejects_missing_wrong_audience_and_expired_tokens` (moved); `test_health_reports_provider_and_configured`; `test_respond_returns_503_llm_unconfigured_when_key_missing`; `test_respond_returns_401_before_llm_check`; `test_respond_maps_agent_timeout_to_504` (override `get_chat_model_or_503` with a `ScriptedChatModel` and monkeypatch `run_store_agent_turn` in the route module to raise `AgentTimeoutError`) | 1 moved + 4 new |
| `unit/security/test_url_policy.py` | `test_ssrf_url_validator_enforces_allowlist_https_and_no_private_ips` | moved |
| `unit/security/test_gateway_token.py` | valid token decodes; wrong audience / expired / bad signature raise `GatewayTokenError`; short secret raises `ValueError` | new |
| `unit/integrations/test_image_fetcher.py` | `test_fetch_image_data_uri_enforces_host_allowlist_and_byte_cap` (moved); non-allowlisted MIME → `None`; non-200 → `None` | 1 moved + 2 new |
| `unit/integrations/test_denden_tools_client.py` | sends `Authorization: Bearer <scope>`; strips `None` query params; maps 409 `{"code": "paid_order_requires_owner_refund"}` to `DenDenToolsError`; rejects non-allowlisted base URL | new |
| `unit/integrations/test_llm_factory.py` | missing key → `LlmUnconfiguredError`; unsupported provider → `LlmUnconfiguredError`; temperature omitted when `None` | new |
| `unit/agent/test_prompts.py` | agent name/store name present; payment trigger note only for `payment_succeeded` | new |
| `unit/agent/test_input_builder.py` | owner prefix, product-card summary, meta notes, `[SYSTEM_EVENT]` on payment trigger | new |
| `unit/agent/test_tool_effects.py` | each rule in §4.16, including the 2-image cap and non-dict results | new |
| `unit/agent/test_output_mapper.py` | invalid/duplicate product ids, cap at 5, invalid order id → `None`, empty text → `None` | new |
| `architecture/test_import_boundaries.py` | parse every `app/**/*.py` with `ast`, collect `import`/`from` targets, assert §3.1 table | new |

### 8.3 Done criteria for the test suite

`uv run --no-sync pytest -v` → all tests pass, **0 failed, 0 warnings** (the
`temperature`-ignored `UserWarning` disappears with C3), and the 9 pre-existing test cases are all
still present (moved, not deleted).

---

## 9. Configuration reference (`.env.example` after the change)

```env
GEMINI_API_KEY=your-gemini-api-key
GEMINI_MODEL=gemini-2.5-flash
LLM_PROVIDER=gemini
# LLM_TEMPERATURE=0.2          # optional; omit for models with fixed sampling (gemini-2.5-flash)
INTERNAL_SHARED_SECRET=replace-with-at-least-32-character-shared-secret
ALLOWED_IMAGE_HOSTS=127.0.0.1,localhost
INTERNAL_TOOLS_ALLOWED_HOSTS=127.0.0.1,localhost
MAX_IMAGE_BYTES=5242880
MAX_TOOL_STEPS=5
AGENT_TIMEOUT_SECONDS=25
TOOL_HTTP_TIMEOUT_SECONDS=10
```

`INTERNAL_SHARED_SECRET` must equal DenDen Core's `StoreAiAgent:InternalSharedSecret`.

`pyproject.toml` additions:

```toml
[tool.setuptools.packages.find]
include = ["app*"]
```

---

## 10. Implementation plan (order and commits)

Do the steps in order. After **every** step run `uv run --no-sync pytest -v` and keep it green.
One commit per step (message in brackets). Do not batch steps.

1. **Core + schemas.** Create `app/core/{config,logging,errors}.py` and `app/schemas/{respond,health}.py`;
   point all imports at them; delete `app/config.py`, `app/schemas.py`.
   *[refactor: extract core config, logging, errors, and wire schemas]*
2. **Security split.** Create `app/security/{gateway_token,url_policy}.py`; delete `app/security.py`.
   Temporarily keep the FastAPI dependency in `app/main.py` calling `decode_gateway_token`.
   *[refactor: split pure gateway token and url policy modules]*
3. **Integrations.** Create `app/integrations/{denden_tools,media,llm}/…` with C1 (required client),
   C2 (single streaming path), C3 (optional temperature); delete `app/tools_client.py`,
   `app/media.py`, `app/llm.py`. In the still-flat graph, pass the request's client explicitly.
   *[refactor: move outbound adapters into integrations package]*
4. **Agent package.** Create all `app/agent/*` modules per §4.11–§4.21; delete `app/graph.py`,
   `app/prompts.py`. *[refactor: decompose agent loop into cohesive modules]*
5. **API layer + app factory.** Create `app/api/{lifespan,dependencies}.py`, `app/api/routes/{health,respond}.py`;
   rewrite `app/main.py` as `create_app()` (C4). *[refactor: add api layer, lifespan http client, and app factory]*
6. **Test reorganization.** Create `tests/support/`, move existing tests into `tests/flows/`,
   `tests/api/`, `tests/unit/…`; slim `tests/conftest.py`. *[test: reorganize suite into support, unit, flows, api]*
7. **New tests.** Add every "new" test from §8.2 including `test_import_boundaries.py`.
   *[test: add unit, api, and import-boundary tests]*
8. **Packaging.** Apply C5 (`pyproject.toml` package discovery; run `uv lock` and commit `uv.lock`;
   add `LLM_TEMPERATURE` to `.env.example`). *[build: explicit package discovery and lockfile]*
9. **Docs.** Update `README.md` (module map pointing to this file; commands unchanged).
   *[docs: update readme for new structure]*

### 10.1 Final verification (must all pass before reporting done)

1. `uv run --no-sync pytest -v` → all pass, 0 failed, 0 warnings; report exact counts.
2. Start `uv run --no-sync uvicorn app.main:app --host 127.0.0.1 --port 8090`, then:
   - `GET /health` → `200` `{"status":"ok","provider":"gemini","model":"gemini-2.5-flash","configured":true}`
   - `POST /v1/store-agent/respond` without token → `401` `{"detail":"invalid_gateway_token"}`
   - With a valid gateway JWT and `GEMINI_API_KEY` unset → `503` `{"detail":"llm_unconfigured"}`
3. With DenDen.Api running on `:5027` and a real key in `.env`, re-run the live scenario script
   (`verify_gemini_e2e.py` in the previous session's scratch folder, or an equivalent): identity +
   catalog turn, Pay-in-Chat → `payment_prompt`, sandbox pay → `payment_succeeded` follow-up,
   paid-order refund request → `handlingMode == "human"`. Clean up test accounts afterwards.
4. `git status` clean; no file listed in "must not exist" (§2) remains.
5. DenDen Core repository: **no changes** (`git status` clean there too).

---

## 11. Extension guidelines (after this phase)

- **New LLM tool:** add the client method in `integrations/denden_tools/client.py` (only if a new
  DenDen endpoint exists), add the `@tool` in `agent/tools.py`, add any outcome rule in
  `agent/tool_effects.py` (+ state field in `agent/state.py` + mapping in `agent/output_mapper.py`
  + schema field in `schemas/respond.py` only if DenDen Core must receive it), mention it in
  `agent/prompts.py`, and add unit + flow tests.
- **New LLM provider:** add a branch in `integrations/llm/factory.py` and any provider settings in
  `core/config.py`. Nothing in `agent/` changes.
- **New trigger kind:** extend the `Literal` in `schemas/respond.py` (coordinated with DenDen Core),
  then `agent/prompts.py` and `agent/input_builder.py`.
- **New route:** new file in `api/routes/`, registered in `main.py`.

---

## 12. Known product issues — OUT OF SCOPE for this phase

Observed during the live Gemini run (2026-12-04). Record only; do not fix during the restructuring.

1. **Duplicate draft orders after a timeout.** A turn that times out after `prepare_payment_prompt`
   succeeded leaves a draft order; the next trigger derives a new `client_order_id` from its own
   `trigger_id`, so a second draft is created (observed `DD-261204-B427C9` and `DD-261204-B9407B`).
2. **Gemini `503 UNAVAILABLE` / free-tier `429` retries consume the 25 s turn budget** inside the
   Google SDK's automatic retries, which can produce `504 store_ai_timeout`.
3. **`order_summary` system text** emitted by DenDen Core says "Choose Cash on Delivery or Pay in
   Chat", which conflicts with the natural-language payment selection decision (DenDen Core side).
4. **Lexical catalog fallback** in DenDen Core (`ProductRepository` single-phrase `ILIKE`) does not
   match `"blue hoodie"` to `"Blue Linen Hoodie"` when vector search is unavailable (DenDen Core side).
