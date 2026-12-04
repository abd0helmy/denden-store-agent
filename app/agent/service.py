import asyncio

import httpx
from langchain_core.language_models.chat_models import BaseChatModel

from app.agent.graph import build_agent_graph
from app.agent.output_mapper import map_final_state
from app.agent.runtime import AgentRuntime
from app.agent.state import initial_state
from app.agent.tools import build_agent_tools
from app.core.config import Settings
from app.core.errors import AgentTimeoutError
from app.integrations.denden_tools.client import DenDenToolsClient
from app.schemas.respond import StoreAiRespondRequest, StoreAiRespondResponse


async def run_store_agent_turn(
    request: StoreAiRespondRequest,
    model: BaseChatModel,
    settings: Settings,
    http_client: httpx.AsyncClient,
) -> StoreAiRespondResponse:
    tools_client = DenDenToolsClient(
        base_url=request.internal_tools_base_url,
        scope_token=request.scope_token,
        allowed_hosts=settings.allowed_tools_host_set(),
        http_client=http_client,
        timeout_seconds=settings.tool_http_timeout_seconds,
    )
    tool_list = build_agent_tools(tools_client, request.trigger_id)
    runtime = AgentRuntime(
        request=request,
        settings=settings,
        model=model,
        model_with_tools=model.bind_tools(tool_list),
        tools_by_name={t.name: t for t in tool_list},
        http_client=http_client,
        allowed_image_hosts=frozenset(settings.allowed_image_host_set()),
    )

    compiled = build_agent_graph(runtime)
    try:
        final_state = await asyncio.wait_for(
            compiled.ainvoke(initial_state()),
            timeout=settings.agent_timeout_seconds,
        )
    except asyncio.TimeoutError as exc:
        raise AgentTimeoutError("Agent turn exceeded agent_timeout_seconds.") from exc

    return map_final_state(final_state)
