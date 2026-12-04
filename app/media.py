import base64
import logging
import httpx

from app.security.url_policy import validate_safe_url

logger = logging.getLogger("denden_store_agent")
_ALLOWED_MIME_TYPES = {"image/png", "image/jpeg", "image/webp"}


async def fetch_image_data_uri(
    url: str,
    allowed_hosts: set[str],
    max_bytes: int,
    timeout_seconds: float = 10.0,
    http_client: httpx.AsyncClient | None = None,
) -> str | None:
    """Download an allowlisted signed image URL safely with streaming byte caps and return a data URI."""
    try:
        safe_url = validate_safe_url(url, allowed_hosts)
    except ValueError as exc:
        logger.warning("Blocked unsafe image URL (%s).", str(exc))
        return None

    try:
        if http_client is not None:
            resp = await http_client.get(safe_url, follow_redirects=False, timeout=timeout_seconds)
            if resp.status_code != 200 or len(resp.content) > max_bytes:
                return None
            content_type = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
            if content_type not in _ALLOWED_MIME_TYPES:
                return None
            encoded = base64.b64encode(resp.content).decode("ascii")
            return f"data:{content_type};base64,{encoded}"

        async with httpx.AsyncClient(follow_redirects=False, timeout=timeout_seconds) as client:
            async with client.stream("GET", safe_url) as resp:
                if resp.status_code != 200:
                    return None
                content_type = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
                if content_type not in _ALLOWED_MIME_TYPES:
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
