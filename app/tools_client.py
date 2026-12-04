from typing import Any
import httpx

from app.security.url_policy import validate_safe_url


class DenDenToolsError(Exception):
    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.status_code = status_code
        self.code = code
        self.message = message


class DenDenToolsClient:
    """Async HTTP client calling DenDen.Api's tenant-scoped internal tool endpoints."""

    def __init__(
        self,
        base_url: str,
        scope_token: str,
        allowed_hosts: set[str],
        timeout_seconds: float = 10.0,
        http_client: httpx.AsyncClient | None = None,
    ):
        safe_base = validate_safe_url(base_url.rstrip("/"), allowed_hosts)
        self._base_url = safe_base
        self._headers = {
            "Authorization": f"Bearer {scope_token}",
            "Accept": "application/json",
        }
        self._timeout = timeout_seconds
        self._external_client = http_client

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self._base_url}/api/internal/store-agent/tools{path}"
        cleaned_params = {k: v for k, v in (params or {}).items() if v is not None}

        if self._external_client is not None:
            resp = await self._external_client.request(
                method,
                url,
                headers=self._headers,
                params=cleaned_params,
                json=json_body,
                timeout=self._timeout,
                follow_redirects=False,
            )
        else:
            async with httpx.AsyncClient(follow_redirects=False, timeout=self._timeout) as client:
                resp = await client.request(
                    method,
                    url,
                    headers=self._headers,
                    params=cleaned_params,
                    json=json_body,
                )

        if resp.status_code >= 400:
            code = f"http_{resp.status_code}"
            detail = "Tool request failed."
            try:
                err_data = resp.json()
                code = str(err_data.get("code") or err_data.get("title") or code)
                detail = str(err_data.get("detail") or detail)
            except ValueError:
                pass
            raise DenDenToolsError(resp.status_code, code, detail)

        return resp.json() if resp.content else {}

    async def search_catalog(
        self,
        query: str | None = None,
        chat_image_id: str | None = None,
        category: str | None = None,
        min_price: float | None = None,
        max_price: float | None = None,
        include_out_of_stock: bool = False,
        limit: int = 8,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "query": query,
            "chatImageId": chat_image_id,
            "category": category,
            "minPrice": min_price,
            "maxPrice": max_price,
            "includeOutOfStock": include_out_of_stock,
            "limit": limit,
        }
        return await self._request("POST", "/search-catalog", json_body=body)

    async def get_product_details(self, product_id: str, include_image_urls: bool = False) -> dict[str, Any]:
        return await self._request(
            "GET",
            f"/products/{product_id}",
            params={"includeImageUrls": str(include_image_urls).lower()},
        )

    async def get_store_info(
        self,
        country_code: str | None = None,
        region: str | None = None,
        city: str | None = None,
        district: str | None = None,
    ) -> dict[str, Any]:
        return await self._request(
            "GET",
            "/store-info",
            params={
                "countryCode": country_code,
                "region": region,
                "city": city,
                "district": district,
            },
        )

    async def get_checkout_context(self) -> dict[str, Any]:
        return await self._request("GET", "/checkout-context")

    async def confirm_cod_order(
        self,
        client_order_id: str,
        items: list[dict[str, Any]],
        shipping_address_id: str,
        customer_notes: str | None = None,
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            "/confirm-cod-order",
            json_body={
                "clientOrderId": client_order_id,
                "items": items,
                "shippingAddressId": shipping_address_id,
                "customerNotes": customer_notes,
            },
        )

    async def prepare_payment_prompt(
        self,
        client_order_id: str,
        items: list[dict[str, Any]],
        shipping_address_id: str | None = None,
        customer_notes: str | None = None,
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            "/prepare-payment-prompt",
            json_body={
                "clientOrderId": client_order_id,
                "items": items,
                "shippingAddressId": shipping_address_id,
                "customerNotes": customer_notes,
            },
        )

    async def list_customer_orders(self, limit: int = 10) -> dict[str, Any]:
        return await self._request("GET", "/orders", params={"limit": limit})

    async def cancel_order(self, order_id: str, reason: str | None = None) -> dict[str, Any]:
        return await self._request(
            "POST",
            "/cancel-order",
            json_body={"orderId": order_id, "reason": reason},
        )

    async def escalate_to_human(self, reason: str | None = None) -> dict[str, Any]:
        return await self._request("POST", "/escalate", json_body={"reason": reason})
