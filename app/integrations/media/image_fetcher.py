import base64
from collections.abc import Set as AbstractSet

import httpx

from app.core.logging import get_logger
from app.security.url_policy import validate_safe_url

ALLOWED_IMAGE_MIME_TYPES = frozenset({"image/png", "image/jpeg", "image/webp"})


async def fetch_image_data_uri(
    url: str,
    allowed_hosts: AbstractSet[str],
    max_bytes: int,
    http_client: httpx.AsyncClient,
    timeout_seconds: float = 10.0,
) -> str | None:
    """Download an allowlisted signed image URL safely with streaming byte caps and return a data URI."""
    logger = get_logger()
    try:
        safe_url = validate_safe_url(url, allowed_hosts)
    except ValueError as exc:
        logger.warning("Blocked unsafe image URL (%s).", type(exc).__name__)
        return None

    try:
        async with http_client.stream(
            "GET",
            safe_url,
            follow_redirects=False,
            timeout=timeout_seconds,
        ) as resp:
            if resp.status_code != 200:
                return None

            content_type = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
            if content_type not in ALLOWED_IMAGE_MIME_TYPES:
                return None

            buf = bytearray()
            async for chunk in resp.aiter_bytes():
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    logger.warning("Image exceeded max byte cap; skipped.")
                    return None

            encoded = base64.b64encode(bytes(buf)).decode("ascii")
            return f"data:{content_type};base64,{encoded}"
    except httpx.HTTPError as exc:
        logger.warning("Failed to fetch signed image (%s).", type(exc).__name__)
        return None
