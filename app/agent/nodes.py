import json
import uuid
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from app.agent.input_builder import build_input_messages
from app.agent.message_utils import extract_text, extract_usage
from app.agent.runtime import AgentRuntime
from app.agent.state import AgentState
from app.agent.tool_effects import MAX_INSPECTED_PRODUCT_IMAGES, TurnEffects, apply_tool_result
from app.integrations.denden_tools.errors import DenDenToolsError
from app.integrations.media.image_fetcher import fetch_image_data_uri


async def prepare_input_node(state: AgentState, runtime: AgentRuntime) -> dict[str, Any]:
    return {"messages": await build_input_messages(runtime)}


async def agent_node(state: AgentState, runtime: AgentRuntime) -> dict[str, Any]:
    # If max tool steps reached, invoke base model without tools so it produces a final text reply.
    invoker = runtime.model if state["tool_steps"] >= runtime.settings.max_tool_steps else runtime.model_with_tools
    ai_msg = await invoker.ainvoke(state["messages"])
    in_tok, out_tok = extract_usage(ai_msg)
    return {
        "messages": [ai_msg],
        "input_tokens": state["input_tokens"] + in_tok,
        "output_tokens": state["output_tokens"] + out_tok,
    }


async def tools_node(state: AgentState, runtime: AgentRuntime) -> dict[str, Any]:
    last_msg = state["messages"][-1]
    tool_calls = getattr(last_msg, "tool_calls", []) or []

    new_messages: list[BaseMessage] = []
    effects = TurnEffects(
        payment_prompt_order_id=state["payment_prompt_order_id"],
        escalated=state["escalated"],
    )

    for call in tool_calls:
        name = call.get("name", "")
        args = call.get("args") or {}
        call_id = call.get("id") or str(uuid.uuid4())
        tool_obj = runtime.tools_by_name.get(name)

        if tool_obj is None:
            result_payload: Any = {"error": "unknown_tool", "message": f"Unknown tool '{name}'."}
        else:
            try:
                result_payload = await tool_obj.ainvoke(args)
            except DenDenToolsError as err:
                result_payload = {"error": err.code, "status": err.status_code, "message": err.message}
            except Exception as exc:
                result_payload = {"error": "tool_execution_failed", "message": type(exc).__name__}

        apply_tool_result(effects, name, args, result_payload)

        new_messages.append(
            ToolMessage(
                content=json.dumps(result_payload, ensure_ascii=False),
                tool_call_id=call_id,
                name=name,
            )
        )

    if effects.product_images_to_inspect:
        content_blocks: list[dict[str, Any]] = [
            {"type": "text", "text": "Attached candidate product photo(s) requested for visual inspection:"}
        ]
        attached_any = False
        for pid, signed_url in effects.product_images_to_inspect[:MAX_INSPECTED_PRODUCT_IMAGES]:
            data_uri = await fetch_image_data_uri(
                signed_url,
                runtime.allowed_image_hosts,
                runtime.settings.max_image_bytes,
                runtime.http_client,
                runtime.settings.tool_http_timeout_seconds,
            )
            if data_uri:
                content_blocks.append({"type": "text", "text": f"Product {pid} photo:"})
                content_blocks.append({"type": "image_url", "image_url": {"url": data_uri}})
                attached_any = True
        if attached_any:
            new_messages.append(HumanMessage(content=content_blocks))

    return {
        "messages": new_messages,
        "recommended_product_ids": effects.added_product_ids,
        "payment_prompt_order_id": effects.payment_prompt_order_id,
        "escalated": effects.escalated,
        "tool_steps": state["tool_steps"] + 1,
    }


async def finalize_node(state: AgentState, runtime: AgentRuntime) -> dict[str, Any]:
    last_ai = next((m for m in reversed(state["messages"]) if isinstance(m, AIMessage)), None)
    if last_ai is not None and extract_text(last_ai.content):
        return {}

    final_msg = await runtime.model.ainvoke(
        [
            *state["messages"],
            HumanMessage(
                content="Do not call any more tools. Reply directly to the customer using the information gathered so far."
            ),
        ]
    )
    in_tok, out_tok = extract_usage(final_msg)
    return {
        "messages": [final_msg],
        "input_tokens": state["input_tokens"] + in_tok,
        "output_tokens": state["output_tokens"] + out_tok,
    }


def route_after_agent(state: AgentState, runtime: AgentRuntime) -> Literal["tools", "finalize"]:
    last_msg = state["messages"][-1]
    tool_calls = getattr(last_msg, "tool_calls", []) or []
    if tool_calls and state["tool_steps"] < runtime.settings.max_tool_steps:
        return "tools"
    return "finalize"
