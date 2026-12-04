import asyncio
import json
import operator
import uuid
from typing import Annotated, Any, TypedDict

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from app.core.config import Settings
from app.integrations.denden_tools.client import DenDenToolsClient
from app.integrations.denden_tools.errors import DenDenToolsError
from app.integrations.media.image_fetcher import fetch_image_data_uri
from app.prompts import build_system_prompt
from app.schemas.respond import StoreAiRespondRequest, StoreAiRespondResponse, StoreAiTokenUsage


class OrderLineItemArg(BaseModel):
    product_id: str = Field(description="UUID of the product in this store")
    quantity: int = Field(ge=1, le=99, description="Quantity to order (1..99)")


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    recommended_product_ids: Annotated[list[str], operator.add]
    payment_prompt_order_id: str | None
    escalated: bool
    tool_steps: int
    input_tokens: int
    output_tokens: int


def _extract_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        return "\n".join(p for p in parts if p).strip()
    return str(content).strip()


def _extract_usage(msg: AIMessage) -> tuple[int, int]:
    meta = getattr(msg, "usage_metadata", None) or {}
    if isinstance(meta, dict):
        return int(meta.get("input_tokens") or 0), int(meta.get("output_tokens") or 0)
    return 0, 0


async def run_store_agent_turn(
    request: StoreAiRespondRequest,
    model: BaseChatModel,
    settings: Settings,
    http_client: httpx.AsyncClient,
) -> StoreAiRespondResponse:
    allowed_tools_hosts = settings.allowed_tools_host_set()
    allowed_image_hosts = settings.allowed_image_host_set()

    tools_client = DenDenToolsClient(
        base_url=request.internal_tools_base_url,
        scope_token=request.scope_token,
        allowed_hosts=allowed_tools_hosts,
        http_client=http_client,
        timeout_seconds=settings.tool_http_timeout_seconds,
    )

    @tool
    async def search_catalog(
        query: str | None = None,
        chat_image_id: str | None = None,
        category: str | None = None,
        min_price: float | None = None,
        max_price: float | None = None,
        include_out_of_stock: bool = False,
        limit: int = 8,
    ) -> dict[str, Any]:
        """Search this store's active catalog by text, customer chat_image_id, or both, with optional filters."""
        return await tools_client.search_catalog(
            query=query,
            chat_image_id=chat_image_id,
            category=category,
            min_price=min_price,
            max_price=max_price,
            include_out_of_stock=include_out_of_stock,
            limit=limit,
        )

    @tool
    async def get_product_details(product_id: str, include_image_urls: bool = False) -> dict[str, Any]:
        """Fetch live product price, status, description, tags, and optionally signed image URLs for visual inspection."""
        return await tools_client.get_product_details(product_id=product_id, include_image_urls=include_image_urls)

    @tool
    async def get_store_info(
        country_code: str | None = None,
        region: str | None = None,
        city: str | None = None,
        district: str | None = None,
    ) -> dict[str, Any]:
        """Get store details, delivery areas, and optionally check if a customer location is covered."""
        return await tools_client.get_store_info(
            country_code=country_code,
            region=region,
            city=city,
            district=district,
        )

    @tool
    async def get_checkout_context() -> dict[str, Any]:
        """Get customer's saved shipping addresses (with delivery area match) and whether they have saved cards (brand/last4 only)."""
        return await tools_client.get_checkout_context()

    @tool
    async def confirm_cod_order(
        items: list[OrderLineItemArg],
        shipping_address_id: str,
        customer_notes: str | None = None,
        client_order_id: str | None = None,
    ) -> dict[str, Any]:
        """Create and confirm a Cash on Delivery order ONLY after the customer explicitly confirmed the order summary in chat."""
        cid = client_order_id or str(uuid.uuid5(uuid.NAMESPACE_URL, f"{request.trigger_id}:cod:{shipping_address_id}"))
        payload_items = [{"productId": i.product_id, "quantity": i.quantity} for i in items]
        return await tools_client.confirm_cod_order(
            client_order_id=cid,
            items=payload_items,
            shipping_address_id=shipping_address_id,
            customer_notes=customer_notes,
        )

    @tool
    async def prepare_payment_prompt(
        items: list[OrderLineItemArg],
        shipping_address_id: str | None = None,
        customer_notes: str | None = None,
        client_order_id: str | None = None,
    ) -> dict[str, Any]:
        """Prepare a server-authoritative draft order for Pay in Chat so DenDen displays the Confirm & Pay button card."""
        cid = client_order_id or str(uuid.uuid5(uuid.NAMESPACE_URL, f"{request.trigger_id}:pay"))
        payload_items = [{"productId": i.product_id, "quantity": i.quantity} for i in items]
        return await tools_client.prepare_payment_prompt(
            client_order_id=cid,
            items=payload_items,
            shipping_address_id=shipping_address_id,
            customer_notes=customer_notes,
        )

    @tool
    async def list_customer_orders(limit: int = 10) -> dict[str, Any]:
        """List this customer's recent orders in this store with status, tracking step, and canCustomerCancel eligibility."""
        return await tools_client.list_customer_orders(limit=limit)

    @tool
    async def cancel_order(order_id: str, reason: str | None = None) -> dict[str, Any]:
        """Cancel an eligible draft or unpaid COD order after customer confirmation. Paid card orders escalate to owner."""
        return await tools_client.cancel_order(order_id=order_id, reason=reason)

    @tool
    async def escalate_to_human(reason: str | None = None) -> dict[str, Any]:
        """Hand the conversation back to the human store owner when merchant help, refunds, or complaints require it."""
        return await tools_client.escalate_to_human(reason=reason)

    @tool
    async def attach_product_cards(product_ids: list[str]) -> dict[str, Any]:
        """Attach up to 5 verified product_id cards to display inline in chat alongside your reply."""
        unique_ids = list(dict.fromkeys(str(pid).strip() for pid in product_ids if str(pid).strip()))[:5]
        return {"attachedProductIds": unique_ids}

    tool_list = [
        search_catalog,
        get_product_details,
        get_store_info,
        get_checkout_context,
        confirm_cod_order,
        prepare_payment_prompt,
        list_customer_orders,
        cancel_order,
        escalate_to_human,
        attach_product_cards,
    ]
    tools_by_name = {t.name: t for t in tool_list}
    model_with_tools = model.bind_tools(tool_list)

    async def prepare_input(_: AgentState) -> dict[str, Any]:
        msgs: list[BaseMessage] = [
            SystemMessage(
                content=build_system_prompt(
                    request.store_profile,
                    request.trigger_kind,
                    request.payment_event,
                )
            )
        ]

        for m in request.messages:
            if m.sender_kind == "customer":
                meta_notes: list[str] = []
                if m.referenced_product_id:
                    meta_notes.append(f"[referenced_product_id={m.referenced_product_id}]")
                if m.image_id:
                    meta_notes.append(f"[chat_image_id={m.image_id}]")
                text_body = " ".join(part for part in [m.text or "", *meta_notes] if part).strip() or "(attachment)"

                if m.signed_image_url:
                    data_uri = await fetch_image_data_uri(
                        m.signed_image_url,
                        allowed_image_hosts,
                        settings.max_image_bytes,
                        http_client,
                        settings.tool_http_timeout_seconds,
                    )
                    if data_uri:
                        msgs.append(
                            HumanMessage(
                                content=[
                                    {"type": "text", "text": text_body},
                                    {"type": "image_url", "image_url": {"url": data_uri}},
                                ]
                            )
                        )
                        continue
                msgs.append(HumanMessage(content=text_body))
            elif m.sender_kind in {"store_bot", "store_owner"}:
                prefix = "[Owner] " if m.sender_kind == "store_owner" else ""
                summary = m.text or (f"[{m.type}]" if not m.product_card else f"[product_card: {m.product_card.name}]")
                msgs.append(AIMessage(content=f"{prefix}{summary}"))

        if request.trigger_kind == "payment_succeeded" and request.payment_event is not None:
            msgs.append(
                HumanMessage(
                    content=(
                        f"[SYSTEM_EVENT] Customer payment succeeded for order {request.payment_event.order_number}. "
                        "Write the friendly confirmation follow-up."
                    )
                )
            )

        return {"messages": msgs}

    async def agent_node(state: AgentState) -> dict[str, Any]:
        # If max tool steps reached, invoke base model without tools so it produces a final text reply.
        invoker = model if state["tool_steps"] >= settings.max_tool_steps else model_with_tools
        ai_msg = await invoker.ainvoke(state["messages"])
        in_tok, out_tok = _extract_usage(ai_msg)
        return {
            "messages": [ai_msg],
            "input_tokens": state["input_tokens"] + in_tok,
            "output_tokens": state["output_tokens"] + out_tok,
        }

    async def tools_node(state: AgentState) -> dict[str, Any]:
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", []) or []

        new_messages: list[BaseMessage] = []
        added_product_ids: list[str] = []
        payment_order_id = state["payment_prompt_order_id"]
        escalated = state["escalated"]
        product_image_urls_to_inspect: list[tuple[str, str]] = []

        for call in tool_calls:
            name = call.get("name", "")
            args = call.get("args") or {}
            call_id = call.get("id") or str(uuid.uuid4())
            tool_obj = tools_by_name.get(name)

            if tool_obj is None:
                result_payload: Any = {"error": "unknown_tool", "message": f"Unknown tool '{name}'."}
            else:
                try:
                    result_payload = await tool_obj.ainvoke(args)
                except DenDenToolsError as err:
                    result_payload = {"error": err.code, "status": err.status_code, "message": err.message}
                except Exception as exc:
                    result_payload = {"error": "tool_execution_failed", "message": type(exc).__name__}

            if isinstance(result_payload, dict):
                if name == "attach_product_cards":
                    for pid in result_payload.get("attachedProductIds") or []:
                        added_product_ids.append(str(pid))
                elif name == "prepare_payment_prompt" and result_payload.get("orderId"):
                    payment_order_id = str(result_payload["orderId"])
                elif name == "escalate_to_human" and result_payload.get("handlingMode") == "human":
                    escalated = True
                elif name == "get_product_details" and args.get("include_image_urls"):
                    pid = str(result_payload.get("productId") or args.get("product_id") or "")
                    for img in (result_payload.get("images") or [])[:2]:
                        signed = img.get("signedDownloadUrl")
                        if signed:
                            product_image_urls_to_inspect.append((pid, str(signed)))

            new_messages.append(
                ToolMessage(
                    content=json.dumps(result_payload, ensure_ascii=False),
                    tool_call_id=call_id,
                    name=name,
                )
            )

        if product_image_urls_to_inspect:
            content_blocks: list[dict[str, Any]] = [
                {"type": "text", "text": "Attached candidate product photo(s) requested for visual inspection:"}
            ]
            attached_any = False
            for pid, signed_url in product_image_urls_to_inspect[:2]:
                data_uri = await fetch_image_data_uri(
                    signed_url,
                    allowed_image_hosts,
                    settings.max_image_bytes,
                    http_client,
                    settings.tool_http_timeout_seconds,
                )
                if data_uri:
                    content_blocks.append({"type": "text", "text": f"Product {pid} photo:"})
                    content_blocks.append({"type": "image_url", "image_url": {"url": data_uri}})
                    attached_any = True
            if attached_any:
                new_messages.append(HumanMessage(content=content_blocks))

        return {
            "messages": new_messages,
            "recommended_product_ids": added_product_ids,
            "payment_prompt_order_id": payment_order_id,
            "escalated": escalated,
            "tool_steps": state["tool_steps"] + 1,
        }

    def route_after_agent(state: AgentState) -> str:
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", []) or []
        if tool_calls and state["tool_steps"] < settings.max_tool_steps:
            return "tools"
        return "finalize"

    async def finalize_node(state: AgentState) -> dict[str, Any]:
        last_ai = next((m for m in reversed(state["messages"]) if isinstance(m, AIMessage)), None)
        if last_ai is not None and _extract_text(last_ai.content):
            return {}

        final_msg = await model.ainvoke(
            [
                *state["messages"],
                HumanMessage(
                    content="Do not call any more tools. Reply directly to the customer using the information gathered so far."
                ),
            ]
        )
        in_tok, out_tok = _extract_usage(final_msg)
        return {
            "messages": [final_msg],
            "input_tokens": state["input_tokens"] + in_tok,
            "output_tokens": state["output_tokens"] + out_tok,
        }

    graph = StateGraph(AgentState)
    graph.add_node("prepare_input", prepare_input)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "prepare_input")
    graph.add_edge("prepare_input", "agent")
    graph.add_conditional_edges("agent", route_after_agent, {"tools": "tools", "finalize": "finalize"})
    graph.add_edge("tools", "agent")
    graph.add_edge("finalize", END)

    compiled = graph.compile()
    initial_state: AgentState = {
        "messages": [],
        "recommended_product_ids": [],
        "payment_prompt_order_id": None,
        "escalated": False,
        "tool_steps": 0,
        "input_tokens": 0,
        "output_tokens": 0,
    }

    final_state = await asyncio.wait_for(
        compiled.ainvoke(initial_state),
        timeout=settings.agent_timeout_seconds,
    )

    reply_text = ""
    for msg in reversed(final_state["messages"]):
        if isinstance(msg, AIMessage):
            candidate = _extract_text(msg.content)
            if candidate:
                reply_text = candidate
                break

    valid_card_ids: list[uuid.UUID] = []
    seen: set[uuid.UUID] = set()
    for raw_pid in final_state["recommended_product_ids"]:
        try:
            parsed = uuid.UUID(str(raw_pid))
            if parsed not in seen:
                seen.add(parsed)
                valid_card_ids.append(parsed)
        except ValueError:
            continue

    prompt_order_uuid: uuid.UUID | None = None
    if final_state["payment_prompt_order_id"]:
        try:
            prompt_order_uuid = uuid.UUID(str(final_state["payment_prompt_order_id"]))
        except ValueError:
            prompt_order_uuid = None

    return StoreAiRespondResponse(
        reply_text=reply_text or None,
        product_card_ids=valid_card_ids[:5],
        payment_prompt_order_id=prompt_order_uuid,
        escalated=bool(final_state["escalated"]),
        usage=StoreAiTokenUsage(
            input_tokens=final_state["input_tokens"],
            output_tokens=final_state["output_tokens"],
        ),
    )
