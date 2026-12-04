import pytest

from app.security.url_policy import validate_safe_url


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
