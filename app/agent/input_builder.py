from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.agent.prompts import build_system_prompt
from app.agent.runtime import AgentRuntime
from app.integrations.media.image_fetcher import fetch_image_data_uri


async def build_input_messages(runtime: AgentRuntime) -> list[BaseMessage]:
    request = runtime.request
    settings = runtime.settings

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
                    runtime.allowed_image_hosts,
                    settings.max_image_bytes,
                    runtime.http_client,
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

    # Gemini rejects requests ending in an AIMessage (model prefill) when overlapping bot replies arrive.
    if not isinstance(msgs[-1], HumanMessage):
        msgs.append(HumanMessage(content="Please respond to the customer's latest message above."))

    return msgs
