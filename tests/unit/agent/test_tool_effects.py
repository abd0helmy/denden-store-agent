from app.agent.tool_effects import MAX_INSPECTED_PRODUCT_IMAGES, TurnEffects, apply_tool_result


def test_apply_tool_result_handles_all_side_effects_and_caps() -> None:
    effects = TurnEffects()

    apply_tool_result(effects, "attach_product_cards", {}, "not-a-dict")
    assert effects.added_product_ids == []

    apply_tool_result(effects, "attach_product_cards", {}, {"attachedProductIds": ["p1", "p2"]})
    assert effects.added_product_ids == ["p1", "p2"]

    apply_tool_result(effects, "prepare_payment_prompt", {}, {"orderId": "ord-1"})
    assert effects.payment_prompt_order_id == "ord-1"

    apply_tool_result(effects, "escalate_to_human", {}, {"handlingMode": "ai_agent"})
    assert not effects.escalated
    apply_tool_result(effects, "escalate_to_human", {}, {"handlingMode": "human"})
    assert effects.escalated is True

    apply_tool_result(
        effects,
        "get_product_details",
        {"include_image_urls": False},
        {"productId": "p1", "images": [{"signedDownloadUrl": "https://cdn.denden.test/skip.png"}]},
    )
    assert effects.product_images_to_inspect == []

    apply_tool_result(
        effects,
        "get_product_details",
        {"include_image_urls": True},
        {
            "productId": "p1",
            "images": [
                {"signedDownloadUrl": "https://cdn.denden.test/1.png"},
                {"signedDownloadUrl": "https://cdn.denden.test/2.png"},
                {"signedDownloadUrl": "https://cdn.denden.test/3.png"},
            ],
        },
    )
    assert len(effects.product_images_to_inspect) == MAX_INSPECTED_PRODUCT_IMAGES
    assert effects.product_images_to_inspect == [
        ("p1", "https://cdn.denden.test/1.png"),
        ("p1", "https://cdn.denden.test/2.png"),
    ]
