from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class StoreAiStoreProfile(BaseModel):
    name: str
    handle: str
    agent_name: str
    bio: str | None = None
    description: str | None = None
    category: str | None = None
    city: str | None = None
    address_label: str | None = None
    tone: str = "friendly"
    welcome_message: str | None = None
    custom_instructions: str | None = None
    faq_text: str | None = None


class StoreAiProductCardBrief(BaseModel):
    product_id: UUID
    name: str
    price: float
    currency: str
    status: str


class StoreAiThreadMessage(BaseModel):
    message_id: UUID
    sequence: int
    sender_kind: str
    type: str
    text: str | None = None
    referenced_product_id: UUID | None = None
    product_card: StoreAiProductCardBrief | None = None
    image_id: UUID | None = None
    signed_image_url: str | None = None
    created_at: datetime


class StoreAiPaymentEvent(BaseModel):
    order_id: UUID
    order_number: str
    payment_method: str
    payment_status: str


class StoreAiRespondRequest(BaseModel):
    trigger_kind: Literal["customer_message", "payment_succeeded"]
    trigger_id: UUID
    store_id: UUID
    conversation_id: UUID
    scope_token: str
    internal_tools_base_url: str
    store_profile: StoreAiStoreProfile
    messages: list[StoreAiThreadMessage] = Field(default_factory=list)
    payment_event: StoreAiPaymentEvent | None = None


class StoreAiTokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0


class StoreAiRespondResponse(BaseModel):
    reply_text: str | None = None
    product_card_ids: list[UUID] = Field(default_factory=list)
    payment_prompt_order_id: UUID | None = None
    escalated: bool = False
    usage: StoreAiTokenUsage | None = None
