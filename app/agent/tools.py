import uuid
from typing import Any
from uuid import UUID

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from app.integrations.denden_tools.client import DenDenToolsClient


class OrderLineItemArg(BaseModel):
    product_id: str = Field(description="UUID of the product in this store")
    quantity: int = Field(ge=1, le=99, description="Quantity to order (1..99)")


def cod_client_order_id(trigger_id: UUID, shipping_address_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{trigger_id}:cod:{shipping_address_id}"))


def pay_client_order_id(trigger_id: UUID) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{trigger_id}:pay"))


def build_agent_tools(tools_client: DenDenToolsClient, trigger_id: UUID) -> list[BaseTool]:
    @tool
    async def search_catalog(
        query: str | None = None,
        chat_image_id: str | None = None,
        category: str | None = None,
        min_price: float | None = None,
        max_price: float | None = None,
        include_out_of_stock: bool = False,
        limit: int = 8,
    ) -> dict[str, Any]:
        """Search this store's active catalog by text, customer chat_image_id, or both, with optional filters."""
        return await tools_client.search_catalog(
            query=query,
            chat_image_id=chat_image_id,
            category=category,
            min_price=min_price,
            max_price=max_price,
            include_out_of_stock=include_out_of_stock,
            limit=limit,
        )

    @tool
    async def get_product_details(product_id: str, include_image_urls: bool = False) -> dict[str, Any]:
        """Fetch live product price, status, description, tags, and optionally signed image URLs for visual inspection."""
        return await tools_client.get_product_details(product_id=product_id, include_image_urls=include_image_urls)

    @tool
    async def get_store_info(
        country_code: str | None = None,
        region: str | None = None,
        city: str | None = None,
        district: str | None = None,
    ) -> dict[str, Any]:
        """Get store details, delivery areas, and optionally check if a customer location is covered."""
        return await tools_client.get_store_info(
            country_code=country_code,
            region=region,
            city=city,
            district=district,
        )

    @tool
    async def get_checkout_context() -> dict[str, Any]:
        """Get customer's saved shipping addresses (with delivery area match) and whether they have saved cards (brand/last4 only)."""
        return await tools_client.get_checkout_context()

    @tool
    async def confirm_cod_order(
        items: list[OrderLineItemArg],
        shipping_address_id: str,
        customer_notes: str | None = None,
        client_order_id: str | None = None,
    ) -> dict[str, Any]:
        """Create and confirm a Cash on Delivery order ONLY after the customer explicitly confirmed the order summary in chat."""
        cid = client_order_id or cod_client_order_id(trigger_id, shipping_address_id)
        payload_items = [{"productId": i.product_id, "quantity": i.quantity} for i in items]
        return await tools_client.confirm_cod_order(
            client_order_id=cid,
            items=payload_items,
            shipping_address_id=shipping_address_id,
            customer_notes=customer_notes,
        )

    @tool
    async def prepare_payment_prompt(
        items: list[OrderLineItemArg],
        shipping_address_id: str | None = None,
        customer_notes: str | None = None,
        client_order_id: str | None = None,
    ) -> dict[str, Any]:
        """Prepare a server-authoritative draft order for Pay in Chat so DenDen displays the Confirm & Pay button card."""
        cid = client_order_id or pay_client_order_id(trigger_id)
        payload_items = [{"productId": i.product_id, "quantity": i.quantity} for i in items]
        return await tools_client.prepare_payment_prompt(
            client_order_id=cid,
            items=payload_items,
            shipping_address_id=shipping_address_id,
            customer_notes=customer_notes,
        )

    @tool
    async def list_customer_orders(limit: int = 10) -> dict[str, Any]:
        """List this customer's recent orders in this store with status, tracking step, and canCustomerCancel eligibility."""
        return await tools_client.list_customer_orders(limit=limit)

    @tool
    async def cancel_order(order_id: str, reason: str | None = None) -> dict[str, Any]:
        """Cancel an eligible draft or unpaid COD order after customer confirmation. Paid card orders escalate to owner."""
        return await tools_client.cancel_order(order_id=order_id, reason=reason)

    @tool
    async def escalate_to_human(reason: str | None = None) -> dict[str, Any]:
        """Hand the conversation back to the human store owner when merchant help, refunds, or complaints require it."""
        return await tools_client.escalate_to_human(reason=reason)

    @tool
    async def attach_product_cards(product_ids: list[str]) -> dict[str, Any]:
        """Attach up to 5 verified product_id cards to display inline in chat alongside your reply."""
        unique_ids = list(dict.fromkeys(str(pid).strip() for pid in product_ids if str(pid).strip()))[:5]
        return {"attachedProductIds": unique_ids}

    return [
        search_catalog,
        get_product_details,
        get_store_info,
        get_checkout_context,
        confirm_cod_order,
        prepare_payment_prompt,
        list_customer_orders,
        cancel_order,
        escalate_to_human,
        attach_product_cards,
    ]
