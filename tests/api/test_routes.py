from fastapi.testclient import TestClient

from tests.support.factories import make_gateway_token, make_respond_request


def test_gateway_auth_rejects_missing_wrong_audience_and_expired_tokens(app_client: TestClient) -> None:
    req_body = make_respond_request().model_dump(mode="json")

    assert app_client.post("/v1/store-agent/respond", json=req_body).status_code == 401

    wrong_aud = make_gateway_token(audience="denden-store-agent-tools")
    assert app_client.post(
        "/v1/store-agent/respond",
        json=req_body,
        headers={"Authorization": f"Bearer {wrong_aud}"},
    ).status_code == 401

    expired = make_gateway_token(expires_delta_seconds=-60)
    assert app_client.post(
        "/v1/store-agent/respond",
        json=req_body,
        headers={"Authorization": f"Bearer {expired}"},
    ).status_code == 401
