import httpx
import pytest
import respx

from app.integrations.denden_tools.client import DenDenToolsClient
from app.integrations.denden_tools.errors import DenDenToolsError
from tests.support.constants import TOOLS_BASE_URL


@pytest.mark.asyncio
async def test_denden_tools_client_sends_bearer_strips_none_params_and_maps_errors(
    http_client: httpx.AsyncClient,
) -> None:
    client = DenDenToolsClient(
        base_url=TOOLS_BASE_URL,
        scope_token="scope-jwt-123",
        allowed_hosts={"127.0.0.1"},
        http_client=http_client,
    )

    with respx.mock(assert_all_called=True) as mock:
        route = mock.get(f"{TOOLS_BASE_URL}/api/internal/store-agent/tools/store-info").mock(
            return_value=httpx.Response(200, json={"name": "Cairo Wear"})
        )
        cancel_route = mock.post(f"{TOOLS_BASE_URL}/api/internal/store-agent/tools/cancel-order").mock(
            return_value=httpx.Response(
                409,
                json={"code": "paid_order_requires_owner_refund", "detail": "Owner must refund."},
            )
        )

        res = await client.get_store_info(country_code="EG", region=None, city="Maadi", district=None)
        assert res == {"name": "Cairo Wear"}
        req = route.calls[0].request
        assert req.headers["Authorization"] == "Bearer scope-jwt-123"
        assert dict(req.url.params) == {"countryCode": "EG", "city": "Maadi"}

        with pytest.raises(DenDenToolsError) as exc_info:
            await client.cancel_order("ord-1", reason="Refund")
        assert cancel_route.called
        assert exc_info.value.status_code == 409
        assert exc_info.value.code == "paid_order_requires_owner_refund"
        assert exc_info.value.message == "Owner must refund."


def test_denden_tools_client_rejects_non_allowlisted_base_url() -> None:
    with pytest.raises(ValueError):
        DenDenToolsClient(
            base_url="https://evil.example.com",
            scope_token="tok",
            allowed_hosts={"127.0.0.1"},
            http_client=httpx.AsyncClient(),
        )
