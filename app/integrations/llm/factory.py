from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI

from app.core.config import Settings
from app.core.errors import LlmUnconfiguredError


def build_chat_model(settings: Settings) -> BaseChatModel:
    provider = settings.llm_provider.strip().lower()
    if provider == "gemini":
        if not settings.gemini_api_key:
            raise LlmUnconfiguredError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini.")
        kwargs: dict[str, Any] = {
            "model": settings.gemini_model,
            "google_api_key": settings.gemini_api_key,
            "max_retries": settings.llm_max_retries,
        }
        if settings.llm_request_timeout_seconds is not None:
            kwargs["timeout"] = settings.llm_request_timeout_seconds
        if settings.llm_temperature is not None:
            kwargs["temperature"] = settings.llm_temperature
        return ChatGoogleGenerativeAI(**kwargs)

    raise LlmUnconfiguredError(f"Unsupported LLM_PROVIDER '{settings.llm_provider}'.")
