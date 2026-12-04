from uuid import uuid4

import httpx
import pytest
import respx
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agent.service import run_store_agent_turn
from app.schemas.respond import StoreAiPaymentEvent
from tests.conftest import ScriptedChatModel, make_respond_request, make_settings


@pytest.mark.asyncio
async def test_agent_identity_and_catalog_search_with_product_cards() -> None:
    product_id = str(uuid4())
    model = ScriptedChatModel(
        scripted_responses=[
            AIMessage(
                content="",
                tool_calls=[{"id": "c1", "name": "search_catalog", "args": {"query": "blue hoodie", "max_price": 1000}}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"id": "c2", "name": "attach_product_cards", "args": {"product_ids": [product_id]}}],
            ),
            AIMessage(content="Ahlan! I'm Nour. Here is our Blue Hoodie for 750 EGP."),
        ]
    )

    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://127.0.0.1:5027/api/internal/store-agent/tools/search-catalog").mock(
            return_value=httpx.Response(
                200,
                json={
                    "searchMode": "semantic_text",
                    "visualSearchUnavailable": False,
                    "items": [
                        {
                            "productId": product_id,
                            "name": "Blue Hoodie",
                            "price": 750.0,
                            "currency": "EGP",
                            "status": "active",
                        }
                    ],
                },
            )
        )

        async with httpx.AsyncClient() as http:
            res = await run_store_agent_turn(
                make_respond_request(text="Do you have a blue hoodie under 1000?", agent_name="Nour"),
                model=model,
                settings=make_settings(),
                http_client=http,
            )

    assert "Nour" in res.reply_text
    assert [str(pid) for pid in res.product_card_ids] == [product_id]
    assert res.payment_prompt_order_id is None
    assert not res.escalated
    assert isinstance(model.captured_invocations[0][0], SystemMessage)
    assert 'Your name is Nour' in str(model.captured_invocations[0][0].content)


@pytest.mark.asyncio
async def test_image_text_fallback_and_on_demand_product_photo_inspection() -> None:
    chat_img_id = str(uuid4())
    product_id = str(uuid4())

    model = ScriptedChatModel(
        scripted_responses=[
            AIMessage(
                content="",
                tool_calls=[{"id": "c1", "name": "search_catalog", "args": {"query": "blue jacket", "chat_image_id": chat_img_id}}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"id": "c2", "name": "search_catalog", "args": {"query": "blue jacket"}}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"id": "c3", "name": "get_product_details", "args": {"product_id": product_id, "include_image_urls": True}}],
            ),
            AIMessage(content="Yes! Looking at the product photo, it is navy blue with a small chest logo."),
        ]
    )

    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://cdn.denden.test/customer-img.png").mock(
            return_value=httpx.Response(200, content=b"\x89PNG\r\n\x1a\ncust", headers={"content-type": "image/png"})
        )
        mock.get("https://cdn.denden.test/product-img.png").mock(
            return_value=httpx.Response(200, content=b"\x89PNG\r\n\x1a\nprod", headers={"content-type": "image/png"})
        )
        search_route = mock.post("http://127.0.0.1:5027/api/internal/store-agent/tools/search-catalog")
        search_route.side_effect = [
            httpx.Response(200, json={"searchMode": "unavailable", "visualSearchUnavailable": True, "items": []}),
            httpx.Response(
                200,
                json={
                    "searchMode": "keyword_fallback",
                    "visualSearchUnavailable": False,
                    "items": [{"productId": product_id, "name": "Denim Jacket", "price": 900.0, "currency": "EGP", "status": "active"}],
                },
            ),
        ]
        mock.get(f"http://127.0.0.1:5027/api/internal/store-agent/tools/products/{product_id}").mock(
            return_value=httpx.Response(
                200,
                json={
                    "productId": product_id,
                    "name": "Denim Jacket",
                    "price": 900.0,
                    "currency": "EGP",
                    "status": "active",
                    "images": [
                        {
                            "imageId": str(uuid4()),
                            "isCover": True,
                            "sortOrder": 0,
                            "signedDownloadUrl": "https://cdn.denden.test/product-img.png",
                        }
                    ],
                },
            )
        )

        async with httpx.AsyncClient() as http:
            res = await run_store_agent_turn(
                make_respond_request(
                    text="Do you have this in blue?",
                    image_id=chat_img_id,
                    signed_image_url="https://cdn.denden.test/customer-img.png",
                ),
                model=model,
                settings=make_settings(),
                http_client=http,
            )

    assert "navy blue" in (res.reply_text or "").lower()
    # Verify the product photo was injected as a multimodal HumanMessage for vision inspection.
    last_turn_messages = model.captured_invocations[-1]
    assert any(
        isinstance(m, HumanMessage) and isinstance(m.content, list) and any(b.get("type") == "image_url" for b in m.content)
        for m in last_turn_messages
    )


@pytest.mark.asyncio
async def test_pay_in_chat_sets_payment_prompt_order_id_and_payment_succeeded_replies_warmly() -> None:
    product_id = str(uuid4())
    order_id = str(uuid4())
    addr_id = str(uuid4())

    model = ScriptedChatModel(
        scripted_responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "name": "prepare_payment_prompt",
                        "args": {"items": [{"product_id": product_id, "quantity": 1}], "shipping_address_id": addr_id},
                    }
                ],
            ),
            AIMessage(content="Great! Tap Confirm & Pay below to complete your order."),
        ]
    )

    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://127.0.0.1:5027/api/internal/store-agent/tools/prepare-payment-prompt").mock(
            return_value=httpx.Response(
                200,
                json={
                    "orderId": order_id,
                    "orderNumber": "DD-261204-000001",
                    "totalAmount": 750.0,
                    "currency": "EGP",
                    "hasSavedCards": True,
                },
            )
        )

        async with httpx.AsyncClient() as http:
            res = await run_store_agent_turn(
                make_respond_request(text="I'll pay in chat"),
                model=model,
                settings=make_settings(),
                http_client=http,
            )

    assert str(res.payment_prompt_order_id) == order_id

    follow_up_model = ScriptedChatModel(
        scripted_responses=[AIMessage(content="Thank you! Your order DD-261204-000001 is confirmed.")]
    )
    async with httpx.AsyncClient() as http:
        follow_up = await run_store_agent_turn(
            make_respond_request(
                text="Payment completed",
                trigger_kind="payment_succeeded",
                payment_event=StoreAiPaymentEvent(
                    order_id=order_id,
                    order_number="DD-261204-000001",
                    payment_method="in_chat_card",
                    payment_status="succeeded",
                ).model_dump(),
            ),
            model=follow_up_model,
            settings=make_settings(),
            http_client=http,
        )
    assert "DD-261204-000001" in (follow_up.reply_text or "")


@pytest.mark.asyncio
async def test_paid_order_cancellation_escalates_to_owner() -> None:
    order_id = str(uuid4())
    model = ScriptedChatModel(
        scripted_responses=[
            AIMessage(content="", tool_calls=[{"id": "c1", "name": "list_customer_orders", "args": {"limit": 5}}]),
            AIMessage(content="", tool_calls=[{"id": "c2", "name": "escalate_to_human", "args": {"reason": "Paid order refund needed"}}]),
            AIMessage(content="Since this order was already paid by card, I have handed your request to the store owner to process your refund."),
        ]
    )

    with respx.mock(assert_all_called=True) as mock:
        mock.get("http://127.0.0.1:5027/api/internal/store-agent/tools/orders").mock(
            return_value=httpx.Response(
                200,
                json={
                    "orders": [
                        {
                            "orderId": order_id,
                            "orderNumber": "DD-261204-PAID01",
                            "status": "confirmed",
                            "paymentMethod": "in_chat_card",
                            "paymentStatus": "paid",
                            "canCustomerCancel": False,
                            "cancelBlockedReason": "paid_order_requires_owner_refund",
                        }
                    ]
                },
            )
        )
        mock.post("http://127.0.0.1:5027/api/internal/store-agent/tools/escalate").mock(
            return_value=httpx.Response(200, json={"conversationId": str(uuid4()), "handlingMode": "human"})
        )

        async with httpx.AsyncClient() as http:
            res = await run_store_agent_turn(
                make_respond_request(text="Please cancel my last order"),
                model=model,
                settings=make_settings(),
                http_client=http,
            )

    assert res.escalated is True
    assert "store owner" in (res.reply_text or "").lower()


@pytest.mark.asyncio
async def test_max_tool_steps_stops_loop_and_still_returns_text_reply() -> None:
    model = ScriptedChatModel(
        scripted_responses=[
            AIMessage(content="", tool_calls=[{"id": "c1", "name": "get_store_info", "args": {}}]),
            AIMessage(content="", tool_calls=[{"id": "c2", "name": "get_store_info", "args": {}}]),
            AIMessage(content="Here is what I found about our store!"),
        ]
    )

    with respx.mock(assert_all_called=False) as mock:
        mock.get("http://127.0.0.1:5027/api/internal/store-agent/tools/store-info").mock(
            return_value=httpx.Response(200, json={"name": "Cairo Wear", "deliveryAreas": []})
        )
        async with httpx.AsyncClient() as http:
            res = await run_store_agent_turn(
                make_respond_request(text="Where do you deliver?"),
                model=model,
                settings=make_settings(max_tool_steps=1),
                http_client=http,
            )

    assert res.reply_text == "Here is what I found about our store!"


@pytest.mark.asyncio
async def test_cod_confirmation_places_order_after_user_confirms() -> None:
    product_id = str(uuid4())
    addr_id = str(uuid4())
    order_id = str(uuid4())

    model = ScriptedChatModel(
        scripted_responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "name": "confirm_cod_order",
                        "args": {
                            "items": [{"product_id": product_id, "quantity": 1}],
                            "shipping_address_id": addr_id,
                        },
                    }
                ],
            ),
            AIMessage(content="Order DD-261204-COD001 is confirmed with Cash on Delivery!"),
        ]
    )

    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://127.0.0.1:5027/api/internal/store-agent/tools/confirm-cod-order").mock(
            return_value=httpx.Response(
                200,
                json={"id": order_id, "orderNumber": "DD-261204-COD001", "status": "confirmed", "totalAmount": 750.0, "currency": "EGP"},
            )
        )
        async with httpx.AsyncClient() as http:
            res = await run_store_agent_turn(
                make_respond_request(text="Yes, confirm Cash on Delivery!"),
                model=model,
                settings=make_settings(),
                http_client=http,
            )

    assert "DD-261204-COD001" in (res.reply_text or "")
    assert res.payment_prompt_order_id is None
