from uuid import UUID, uuid4

from langchain_core.messages import AIMessage

from app.agent.output_mapper import map_final_state
from app.agent.state import initial_state


def test_map_final_state_dedupes_caps_cards_and_handles_invalid_uuids() -> None:
    ids = [str(uuid4()) for _ in range(6)]
    state = initial_state()
    state["messages"] = [AIMessage(content="First"), AIMessage(content="")]
    state["recommended_product_ids"] = ["not-a-uuid", ids[0], ids[0], ids[1], ids[2], ids[3], ids[4], ids[5]]
    state["payment_prompt_order_id"] = "invalid-uuid"
    state["escalated"] = True
    state["input_tokens"] = 12
    state["output_tokens"] = 7

    res = map_final_state(state)
    assert res.reply_text == "First"
    assert res.product_card_ids == [UUID(x) for x in ids[:5]]
    assert res.payment_prompt_order_id is None
    assert res.escalated is True
    assert res.usage is not None
    assert res.usage.input_tokens == 12
    assert res.usage.output_tokens == 7


def test_map_final_state_returns_none_when_no_ai_text() -> None:
    state = initial_state()
    state["messages"] = [AIMessage(content="")]
    res = map_final_state(state)
    assert res.reply_text is None
