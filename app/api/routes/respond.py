import httpx
from fastapi import APIRouter, Depends, HTTPException, status
from langchain_core.language_models.chat_models import BaseChatModel

from app.agent.service import run_store_agent_turn
from app.api.dependencies import (
    get_chat_model_or_503,
    get_http_client,
    require_gateway_token,
)
from app.core.config import Settings, get_settings
from app.core.errors import AgentTimeoutError
from app.core.logging import get_logger
from app.schemas.respond import StoreAiRespondRequest, StoreAiRespondResponse

router = APIRouter()


@router.post("/v1/store-agent/respond", response_model=StoreAiRespondResponse)
async def respond(
    request: StoreAiRespondRequest,
    _claims: dict = Depends(require_gateway_token),
    model: BaseChatModel = Depends(get_chat_model_or_503),
    settings: Settings = Depends(get_settings),
    http_client: httpx.AsyncClient = Depends(get_http_client),
) -> StoreAiRespondResponse:
    logger = get_logger()
    try:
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
