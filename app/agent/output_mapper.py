import uuid

from langchain_core.messages import AIMessage

from app.agent.message_utils import extract_text
from app.agent.state import AgentState
from app.schemas.respond import StoreAiRespondResponse, StoreAiTokenUsage


def map_final_state(final_state: AgentState) -> StoreAiRespondResponse:
    reply_text = ""
    for msg in reversed(final_state["messages"]):
        if isinstance(msg, AIMessage):
            candidate = extract_text(msg.content)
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
