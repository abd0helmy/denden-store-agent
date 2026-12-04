import hashlib
import ipaddress
import logging
from urllib.parse import urlparse

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import Settings, get_settings

GATEWAY_ISSUER = "denden-core"
GATEWAY_AUDIENCE = "denden-store-agent-gateway"

_bearer_scheme = HTTPBearer(auto_error=False)
logger = logging.getLogger("denden_store_agent")


def derive_hmac_key(shared_secret: str) -> bytes:
    if not shared_secret or len(shared_secret) < 32:
        raise ValueError("INTERNAL_SHARED_SECRET must be at least 32 characters.")
    return hashlib.sha256(shared_secret.encode("utf-8")).digest()


def verify_gateway_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    settings: Settings = Depends(get_settings),
) -> dict:
    if not settings.internal_shared_secret or len(settings.internal_shared_secret) < 32:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="store_ai_unconfigured",
        )

    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid_gateway_token",
        )

    try:
        key = derive_hmac_key(settings.internal_shared_secret)
        return jwt.decode(
            credentials.credentials,
            key,
            algorithms=["HS256"],
            issuer=GATEWAY_ISSUER,
            audience=GATEWAY_AUDIENCE,
            options={"require": ["exp", "iss", "aud"]},
            leeway=5,
        )
    except jwt.PyJWTError as exc:
        logger.warning("Rejected gateway token (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid_gateway_token",
        ) from exc


def validate_safe_url(raw_url: str, allowed_hosts: set[str]) -> str:
    parsed = urlparse(raw_url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("URL must use http or https with a valid hostname.")

    host = parsed.hostname.lower()
    if host not in allowed_hosts:
        raise ValueError(f"Host '{host}' is not in the configured allowlist.")

    # Non-loopback hosts must always use HTTPS and must not resolve directly to private IP literals.
    is_loopback_name = host in {"localhost", "127.0.0.1", "::1"}
    if not is_loopback_name and parsed.scheme != "https":
        raise ValueError("Non-loopback URLs must use https.")

    try:
        ip = ipaddress.ip_address(host)
        if not ip.is_loopback and (ip.is_private or ip.is_link_local or ip.is_reserved or ip.is_multicast):
            raise ValueError("Private or link-local IP literals are not allowed.")
    except ValueError as err:
        # Hostname is a DNS name unless ip_address succeeded and failed policy check.
        if "not allowed" in str(err):
            raise

    return raw_url.strip()
