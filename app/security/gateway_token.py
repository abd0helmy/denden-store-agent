import hashlib

import jwt

from app.core.logging import get_logger

GATEWAY_ISSUER = "denden-core"
GATEWAY_AUDIENCE = "denden-store-agent-gateway"


class GatewayTokenError(Exception):
    """Token missing, malformed, expired, wrong iss/aud, or bad signature."""


def derive_hmac_key(shared_secret: str) -> bytes:
    if not shared_secret or len(shared_secret) < 32:
        raise ValueError("INTERNAL_SHARED_SECRET must be at least 32 characters.")
    return hashlib.sha256(shared_secret.encode("utf-8")).digest()


def decode_gateway_token(token: str, shared_secret: str) -> dict:
    try:
        key = derive_hmac_key(shared_secret)
        return jwt.decode(
            token,
            key,
            algorithms=["HS256"],
            issuer=GATEWAY_ISSUER,
            audience=GATEWAY_AUDIENCE,
            options={"require": ["exp", "iss", "aud"]},
            leeway=5,
        )
    except jwt.PyJWTError as exc:
        get_logger().warning("Rejected gateway token (%s).", type(exc).__name__)
        raise GatewayTokenError(type(exc).__name__) from exc
