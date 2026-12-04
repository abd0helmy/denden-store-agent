from dataclasses import dataclass, field
from typing import Any

MAX_INSPECTED_PRODUCT_IMAGES = 2


@dataclass(slots=True)
class TurnEffects:
    added_product_ids: list[str] = field(default_factory=list)
    payment_prompt_order_id: str | None = None
    escalated: bool = False
    product_images_to_inspect: list[tuple[str, str]] = field(default_factory=list)


def apply_tool_result(effects: TurnEffects, tool_name: str, args: dict[str, Any], result: Any) -> None:
    if not isinstance(result, dict):
        return

    if tool_name == "attach_product_cards":
        for pid in result.get("attachedProductIds") or []:
            effects.added_product_ids.append(str(pid))
    elif tool_name == "prepare_payment_prompt" and result.get("orderId"):
        effects.payment_prompt_order_id = str(result["orderId"])
    elif tool_name == "escalate_to_human" and result.get("handlingMode") == "human":
        effects.escalated = True
    elif tool_name == "get_product_details" and args.get("include_image_urls"):
        pid = str(result.get("productId") or args.get("product_id") or "")
        for img in (result.get("images") or [])[:MAX_INSPECTED_PRODUCT_IMAGES]:
            if len(effects.product_images_to_inspect) >= MAX_INSPECTED_PRODUCT_IMAGES:
                break
            signed = img.get("signedDownloadUrl") if isinstance(img, dict) else None
            if signed:
                effects.product_images_to_inspect.append((pid, str(signed)))
