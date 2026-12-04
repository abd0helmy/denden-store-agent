from datetime import datetime, timezone
from uuid import uuid4

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agent.input_builder import build_input_messages
from app.agent.runtime import AgentRuntime
from app.schemas.respond import (
    StoreAiPaymentEvent,
    StoreAiProductCardBrief,
    StoreAiRespondRequest,
    StoreAiStoreProfile,
    StoreAiThreadMessage,
)
from tests.support.constants import TOOLS_BASE_URL
from tests.support.factories import make_settings
from tests.support.fakes import ScriptedChatModel


@pytest.mark.asyncio
async def test_build_input_messages_formats_history_meta_notes_and_payment_event(
    http_client: httpx.AsyncClient,
) -> None:
    prod_id = uuid4()
    img_id = uuid4()
    req = StoreAiRespondRequest(
        trigger_kind="payment_succeeded",
        trigger_id=uuid4(),
        store_id=uuid4(),
        conversation_id=uuid4(),
        scope_token="scope-tok",
        internal_tools_base_url=TOOLS_BASE_URL,
        store_profile=StoreAiStoreProfile(name="Cairo Wear", handle="cairo", agent_name="Nour"),
        messages=[
            StoreAiThreadMessage(
                message_id=uuid4(),
                sequence=1,
                sender_kind="customer",
                type="text",
                text="Look at this",
                referenced_product_id=prod_id,
                image_id=img_id,
                created_at=datetime.now(timezone.utc),
            ),
            StoreAiThreadMessage(
                message_id=uuid4(),
                sequence=2,
                sender_kind="store_owner",
                type="text",
                text="Checking stock",
                created_at=datetime.now(timezone.utc),
            ),
            StoreAiThreadMessage(
                message_id=uuid4(),
                sequence=3,
                sender_kind="store_bot",
                type="product_card",
                text=None,
                product_card=StoreAiProductCardBrief(
                    product_id=prod_id,
                    name="Blue Hoodie",
                    price=750.0,
                    currency="EGP",
                    status="active",
                ),
                created_at=datetime.now(timezone.utc),
            ),
        ],
        payment_event=StoreAiPaymentEvent(
            order_id=uuid4(),
            order_number="DD-261204-001",
            payment_method="in_chat_card",
            payment_status="succeeded",
        ),
    )

    model = ScriptedChatModel(scripted_responses=[])
    runtime = AgentRuntime(
        request=req,
        settings=make_settings(),
        model=model,
        model_with_tools=model,
        tools_by_name={},
        http_client=http_client,
        allowed_image_hosts=frozenset({"cdn.denden.test"}),
    )

    msgs = await build_input_messages(runtime)
    assert isinstance(msgs[0], SystemMessage)
    assert isinstance(msgs[1], HumanMessage)
    assert f"[referenced_product_id={prod_id}]" in str(msgs[1].content)
    assert f"[chat_image_id={img_id}]" in str(msgs[1].content)
    assert isinstance(msgs[2], AIMessage) and msgs[2].content == "[Owner] Checking stock"
    assert isinstance(msgs[3], AIMessage) and msgs[3].content == "[product_card: Blue Hoodie]"
    assert isinstance(msgs[4], HumanMessage) and "[SYSTEM_EVENT]" in str(msgs[4].content)
    assert "DD-261204-001" in str(msgs[4].content)


@pytest.mark.asyncio
async def test_build_input_messages_appends_human_turn_when_thread_ends_with_bot_message(
    http_client: httpx.AsyncClient,
) -> None:
    req = StoreAiRespondRequest(
        trigger_kind="customer_message",
        trigger_id=uuid4(),
        store_id=uuid4(),
        conversation_id=uuid4(),
        scope_token="scope-tok",
        internal_tools_base_url=TOOLS_BASE_URL,
        store_profile=StoreAiStoreProfile(name="Cairo Wear", handle="cairo", agent_name="Nour"),
        messages=[
            StoreAiThreadMessage(
                message_id=uuid4(),
                sequence=1,
                sender_kind="customer",
                type="text",
                text="Cancel order please",
                created_at=datetime.now(timezone.utc),
            ),
            StoreAiThreadMessage(
                message_id=uuid4(),
                sequence=2,
                sender_kind="store_bot",
                type="text",
                text="Thank you for your payment!",
                created_at=datetime.now(timezone.utc),
            ),
        ],
    )

    model = ScriptedChatModel(scripted_responses=[])
    runtime = AgentRuntime(
        request=req,
        settings=make_settings(),
        model=model,
        model_with_tools=model,
        tools_by_name={},
        http_client=http_client,
        allowed_image_hosts=frozenset({"cdn.denden.test"}),
    )

    msgs = await build_input_messages(runtime)
    assert isinstance(msgs[-1], HumanMessage)
    assert "latest message" in str(msgs[-1].content).lower()
