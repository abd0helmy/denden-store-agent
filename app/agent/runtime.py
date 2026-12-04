from collections.abc import Mapping
from dataclasses import dataclass

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool

from app.core.config import Settings
from app.schemas.respond import StoreAiRespondRequest


@dataclass(frozen=True, slots=True)
class AgentRuntime:
    request: StoreAiRespondRequest
    settings: Settings
    model: BaseChatModel
    model_with_tools: Runnable
    tools_by_name: Mapping[str, BaseTool]
    http_client: httpx.AsyncClient
    allowed_image_hosts: frozenset[str]
