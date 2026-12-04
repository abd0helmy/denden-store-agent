import pytest
import respx
import httpx
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import app
from app.integrations.media.image_fetcher import fetch_image_data_uri
from app.security.url_policy import validate_safe_url
from tests.conftest import SHARED_SECRET, make_gateway_token, make_respond_request, make_settings


def test_gateway_auth_rejects_missing_wrong_audience_and_expired_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERNAL_SHARED_SECRET", SHARED_SECRET)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    get_settings.cache_clear()

    client = TestClient(app)
    req_body = make_respond_request().model_dump(mode="json")

    assert client.post("/v1/store-agent/respond", json=req_body).status_code == 401

    wrong_aud = make_gateway_token(audience="denden-store-agent-tools")
    assert client.post(
        "/v1/store-agent/respond",
        json=req_body,
        headers={"Authorization": f"Bearer {wrong_aud}"},
    ).status_code == 401

    expired = make_gateway_token(expires_delta_seconds=-60)
    assert client.post(
        "/v1/store-agent/respond",
        json=req_body,
        headers={"Authorization": f"Bearer {expired}"},
    ).status_code == 401

    get_settings.cache_clear()


def test_ssrf_url_validator_enforces_allowlist_https_and_no_private_ips() -> None:
    allowed = {"127.0.0.1", "cdn.denden.test"}
    assert validate_safe_url("http://127.0.0.1:5027/api/internal/store-agent/tools/orders", allowed).startswith("http://127.0.0.1")
    assert validate_safe_url("https://cdn.denden.test/photo.png?sig=abc", allowed).startswith("https://")

    with pytest.raises(ValueError):
        validate_safe_url("http://cdn.denden.test/photo.png", allowed)  # non-loopback http rejected

    with pytest.raises(ValueError):
        validate_safe_url("https://169.254.169.254/latest/meta-data", allowed | {"169.254.169.254"})

    with pytest.raises(ValueError):
        validate_safe_url("https://evil.example.com/photo.png", allowed)


@pytest.mark.asyncio
async def test_fetch_image_data_uri_enforces_host_allowlist_and_byte_cap() -> None:
    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://cdn.denden.test/ok.png").mock(
            return_value=httpx.Response(200, content=b"\x89PNG\r\n\x1a\n", headers={"content-type": "image/png"})
        )
        mock.get("https://cdn.denden.test/huge.png").mock(
            return_value=httpx.Response(200, content=b"x" * 2048, headers={"content-type": "image/png"})
        )

        async with httpx.AsyncClient() as http:
            ok = await fetch_image_data_uri(
                "https://cdn.denden.test/ok.png",
                {"cdn.denden.test"},
                max_bytes=1024,
                http_client=http,
            )
            assert ok is not None and ok.startswith("data:image/png;base64,")

            too_big = await fetch_image_data_uri(
                "https://cdn.denden.test/huge.png",
                {"cdn.denden.test"},
                max_bytes=1024,
                http_client=http,
            )
            assert too_big is None

            blocked = await fetch_image_data_uri(
                "https://untrusted.example.com/ok.png",
                {"cdn.denden.test"},
                max_bytes=1024,
                http_client=http,
            )
            assert blocked is None
