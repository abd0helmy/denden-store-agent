from fastapi.testclient import TestClient

from app.api.dependencies import get_chat_model_or_503
from app.core.config import get_settings
from app.core.errors import AgentTimeoutError
from app.main import create_app
from tests.support.factories import make_gateway_token, make_respond_request, make_settings
from tests.support.fakes import ScriptedChatModel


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


def test_health_reports_provider_and_configured(app_client: TestClient) -> None:
    resp = app_client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "provider": "gemini",
        "model": "gemini-2.5-flash",
        "configured": True,
    }


def test_respond_returns_503_llm_unconfigured_when_key_missing() -> None:
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: make_settings(gemini_api_key="")
    req_body = make_respond_request().model_dump(mode="json")
    token = make_gateway_token()

    with TestClient(application) as client:
        resp = client.post(
            "/v1/store-agent/respond",
            json=req_body,
            headers={"Authorization": f"Bearer {token}"},
        )

    assert resp.status_code == 503
    assert resp.json() == {"detail": "llm_unconfigured"}


def test_respond_returns_401_before_llm_check() -> None:
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: make_settings(gemini_api_key="")
    req_body = make_respond_request().model_dump(mode="json")

    with TestClient(application) as client:
        resp = client.post("/v1/store-agent/respond", json=req_body)

    assert resp.status_code == 401
    assert resp.json() == {"detail": "invalid_gateway_token"}


def test_respond_maps_agent_timeout_to_504(monkeypatch) -> None:
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: make_settings()
    application.dependency_overrides[get_chat_model_or_503] = lambda: ScriptedChatModel(scripted_responses=[])

    async def raise_timeout(*_args, **_kwargs):
        raise AgentTimeoutError("timed out")

    monkeypatch.setattr("app.api.routes.respond.run_store_agent_turn", raise_timeout)
    req_body = make_respond_request().model_dump(mode="json")
    token = make_gateway_token()

    with TestClient(application) as client:
        resp = client.post(
            "/v1/store-agent/respond",
            json=req_body,
            headers={"Authorization": f"Bearer {token}"},
        )

    assert resp.status_code == 504
    assert resp.json() == {"detail": "store_ai_timeout"}
