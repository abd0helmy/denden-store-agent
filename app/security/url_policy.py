import ipaddress
from collections.abc import Set as AbstractSet
from urllib.parse import urlparse


def validate_safe_url(raw_url: str, allowed_hosts: AbstractSet[str]) -> str:
    parsed = urlparse(raw_url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("URL must use http or https with a valid hostname.")

    host = parsed.hostname.lower()
    if host not in allowed_hosts:
        raise ValueError(f"Host '{host}' is not in the configured allowlist.")

    # Non-loopback hosts must always use HTTPS and must not resolve directly to private IP literals.
    is_loopback_name = host in {"localhost", "127.0.0.1", "::1"}
    if not is_loopback_name and parsed.scheme != "https":
        raise ValueError("Non-loopback URLs must use https.")

    try:
        ip = ipaddress.ip_address(host)
        if not ip.is_loopback and (ip.is_private or ip.is_link_local or ip.is_reserved or ip.is_multicast):
            raise ValueError("Private or link-local IP literals are not allowed.")
    except ValueError as err:
        # Hostname is a DNS name unless ip_address succeeded and failed policy check.
        if "not allowed" in str(err):
            raise

    return raw_url.strip()
