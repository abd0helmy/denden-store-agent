from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

import jwt

from app.core.config import Settings
from app.schemas.respond import StoreAiRespondRequest, StoreAiStoreProfile, StoreAiThreadMessage
from app.security.gateway_token import GATEWAY_AUDIENCE, GATEWAY_ISSUER, derive_hmac_key
from tests.support.constants import SHARED_SECRET, TOOLS_BASE_URL


def make_settings(**overrides: Any) -> Settings:
    defaults = {
        "gemini_api_key": "test-key",
        "internal_shared_secret": SHARED_SECRET,
        "allowed_image_hosts": "127.0.0.1,localhost,cdn.denden.test",
        "internal_tools_allowed_hosts": "127.0.0.1,localhost",
        "max_tool_steps": 5,
        "agent_timeout_seconds": 10.0,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def make_gateway_token(
    secret: str = SHARED_SECRET,
    audience: str = GATEWAY_AUDIENCE,
    issuer: str = GATEWAY_ISSUER,
    expires_delta_seconds: int = 120,
) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": "denden-api",
        "iss": issuer,
        "aud": audience,
        "iat": int(now.timestamp()),
        "nbf": int(now.timestamp()),
        "exp": int((now + timedelta(seconds=expires_delta_seconds)).timestamp()),
    }
    return jwt.encode(payload, derive_hmac_key(secret), algorithm="HS256")


def make_respond_request(
    *,
    text: str = "Hello",
    agent_name: str = "Nour",
    trigger_kind: str = "customer_message",
    image_id: str | None = None,
    signed_image_url: str | None = None,
    payment_event: dict | None = None,
) -> StoreAiRespondRequest:
    return StoreAiRespondRequest(
        trigger_kind=trigger_kind,
        trigger_id=uuid4(),
        store_id=uuid4(),
        conversation_id=uuid4(),
        scope_token="scope-token-xyz",
        internal_tools_base_url=TOOLS_BASE_URL,
        store_profile=StoreAiStoreProfile(
            name="Cairo Wear",
            handle="cairo-wear",
            agent_name=agent_name,
            tone="friendly",
            custom_instructions="Offer 2-day Cairo delivery.",
            faq_text="Returns within 14 days.",
        ),
        messages=[
            StoreAiThreadMessage(
                message_id=uuid4(),
                sequence=1,
                sender_kind="customer",
                type="image" if image_id else "text",
                text=text,
                image_id=image_id,
                signed_image_url=signed_image_url,
                created_at=datetime.now(timezone.utc),
            )
        ],
        payment_event=payment_event,
    )
