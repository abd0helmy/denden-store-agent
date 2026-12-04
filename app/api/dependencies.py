import httpx
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langchain_core.language_models.chat_models import BaseChatModel

from app.core.config import Settings, get_settings
from app.core.errors import LlmUnconfiguredError
from app.core.logging import get_logger
from app.integrations.llm.factory import build_chat_model
from app.security.gateway_token import GatewayTokenError, decode_gateway_token

_bearer_scheme = HTTPBearer(auto_error=False)


def require_gateway_token(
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


def get_http_client(request: Request) -> httpx.AsyncClient:
    return request.app.state.http_client


def get_chat_model_or_503(
    settings: Settings = Depends(get_settings),
) -> BaseChatModel:
    try:
        return build_chat_model(settings)
    except LlmUnconfiguredError as exc:
        get_logger().warning("LLM provider misconfigured (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="llm_unconfigured",
        ) from exc
