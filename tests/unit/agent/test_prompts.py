from uuid import uuid4

from app.agent.prompts import build_system_prompt
from app.schemas.respond import StoreAiPaymentEvent, StoreAiStoreProfile


def test_build_system_prompt_includes_identity_and_conditional_payment_note() -> None:
    profile = StoreAiStoreProfile(name="Cairo Wear", handle="cairo-wear", agent_name="Nour")

    normal = build_system_prompt(profile, "customer_message", None)
    assert "Nour" in normal
    assert "Cairo Wear" in normal
    assert "concise target product/attribute query" in normal
    assert "include_image_urls=True" in normal
    assert "TRIGGER CONTEXT: Payment succeeded" not in normal

    event = StoreAiPaymentEvent(
        order_id=uuid4(),
        order_number="DD-261204-999",
        payment_method="in_chat_card",
        payment_status="succeeded",
    )
    paid = build_system_prompt(profile, "payment_succeeded", event)
    assert "TRIGGER CONTEXT: Payment succeeded for order DD-261204-999" in paid
