import operator
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    recommended_product_ids: Annotated[list[str], operator.add]
    payment_prompt_order_id: str | None
    escalated: bool
    tool_steps: int
    input_tokens: int
    output_tokens: int


def initial_state() -> AgentState:
    return {
        "messages": [],
        "recommended_product_ids": [],
        "payment_prompt_order_id": None,
        "escalated": False,
        "tool_steps": 0,
        "input_tokens": 0,
        "output_tokens": 0,
    }
