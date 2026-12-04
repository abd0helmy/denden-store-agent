import httpx
import pytest
import respx

from app.integrations.media.image_fetcher import fetch_image_data_uri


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
