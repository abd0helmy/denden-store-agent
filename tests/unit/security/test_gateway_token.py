import pytest

from app.security.gateway_token import (
    GATEWAY_AUDIENCE,
    GATEWAY_ISSUER,
    GatewayTokenError,
    decode_gateway_token,
    derive_hmac_key,
)
from tests.support.constants import SHARED_SECRET
from tests.support.factories import make_gateway_token


def test_valid_gateway_token_decodes() -> None:
    token = make_gateway_token()
    claims = decode_gateway_token(token, SHARED_SECRET)
    assert claims["iss"] == GATEWAY_ISSUER
    assert claims["aud"] == GATEWAY_AUDIENCE
    assert claims["sub"] == "denden-api"


def test_decode_rejects_wrong_audience_expired_and_bad_signature() -> None:
    wrong_aud = make_gateway_token(audience="denden-store-agent-tools")
    with pytest.raises(GatewayTokenError):
        decode_gateway_token(wrong_aud, SHARED_SECRET)

    expired = make_gateway_token(expires_delta_seconds=-60)
    with pytest.raises(GatewayTokenError):
        decode_gateway_token(expired, SHARED_SECRET)

    bad_sig = make_gateway_token(secret="other-secret-at-least-32-characters-long")
    with pytest.raises(GatewayTokenError):
        decode_gateway_token(bad_sig, SHARED_SECRET)


def test_derive_hmac_key_rejects_short_secret() -> None:
    with pytest.raises(ValueError):
        derive_hmac_key("too-short")
