import asyncio
import logging

from fastapi import Depends, FastAPI, HTTPException, status

from app.core.config import Settings, get_settings
from app.graph import run_store_agent_turn
from app.llm import build_chat_model
from app.schemas.respond import StoreAiRespondRequest, StoreAiRespondResponse
from app.security import verify_gateway_token

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
# Prevent httpx from logging full signed URLs or query parameters.
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("denden_store_agent")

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
    except ValueError as exc:
        logger.warning("LLM provider misconfigured (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="llm_unconfigured",
        ) from exc

    try:
        result = await run_store_agent_turn(request, model=model, settings=settings)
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
    except asyncio.TimeoutError as exc:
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
