import logging

import httpx
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.agent.service import run_store_agent_turn
from app.core.config import Settings, get_settings
from app.core.errors import AgentTimeoutError, LlmUnconfiguredError
from app.integrations.llm.factory import build_chat_model
from app.schemas.respond import StoreAiRespondRequest, StoreAiRespondResponse
from app.security.gateway_token import GatewayTokenError, decode_gateway_token

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
# Prevent httpx from logging full signed URLs or query parameters.
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("denden_store_agent")

_bearer_scheme = HTTPBearer(auto_error=False)


def verify_gateway_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    settings: Settings = Depends(get_settings),
) -> dict:
    if not settings.internal_shared_secret or len(settings.internal_shared_secret) < 32:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="store_ai_unconfigured",
        )

    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid_gateway_token",
        )

    try:
        return decode_gateway_token(credentials.credentials, settings.internal_shared_secret)
    except GatewayTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid_gateway_token",
        ) from exc

app = FastAPI(title="DenDen Store AI Agent", version="0.1.0")


@app.get("/health")
async def health(settings: Settings = Depends(get_settings)) -> dict:
    return {
        "status": "ok",
        "provider": settings.llm_provider,
        "model": settings.gemini_model,
        "configured": bool(settings.internal_shared_secret and len(settings.internal_shared_secret) >= 32),
    }


@app.post("/v1/store-agent/respond", response_model=StoreAiRespondResponse)
async def respond(
    request: StoreAiRespondRequest,
    _claims: dict = Depends(verify_gateway_token),
    settings: Settings = Depends(get_settings),
) -> StoreAiRespondResponse:
    try:
        model = build_chat_model(settings)
    except LlmUnconfiguredError as exc:
        logger.warning("LLM provider misconfigured (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="llm_unconfigured",
        ) from exc

    try:
        async with httpx.AsyncClient(follow_redirects=False) as http_client:
            result = await run_store_agent_turn(
                request,
                model=model,
                settings=settings,
                http_client=http_client,
            )
        logger.info(
            "Processed store=%s conv=%s trigger=%s kind=%s cards=%d payment_prompt=%s escalated=%s",
            request.store_id,
            request.conversation_id,
            request.trigger_id,
            request.trigger_kind,
            len(result.product_card_ids),
            result.payment_prompt_order_id is not None,
            result.escalated,
        )
        return result
    except AgentTimeoutError as exc:
        logger.warning(
            "Store agent timed out store=%s conv=%s trigger=%s",
            request.store_id,
            request.conversation_id,
            request.trigger_id,
        )
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="store_ai_timeout",
        ) from exc
