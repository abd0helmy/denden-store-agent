import pytest

from app.core.errors import LlmUnconfiguredError
from app.integrations.llm.factory import build_chat_model
from tests.support.factories import make_settings


def test_build_chat_model_rejects_missing_key_and_unsupported_provider() -> None:
    with pytest.raises(LlmUnconfiguredError):
        build_chat_model(make_settings(gemini_api_key=""))

    with pytest.raises(LlmUnconfiguredError):
        build_chat_model(make_settings(llm_provider="openai"))


def test_build_chat_model_omits_temperature_when_none(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict] = []

    class FakeGemini:
        def __init__(self, **kwargs):
            captured.append(kwargs)

    monkeypatch.setattr("app.integrations.llm.factory.ChatGoogleGenerativeAI", FakeGemini)

    build_chat_model(make_settings(gemini_api_key="k1", llm_temperature=None))
    assert "temperature" not in captured[0]
    assert captured[0]["model"] == "gemini-2.5-flash"

    build_chat_model(make_settings(gemini_api_key="k1", llm_temperature=0.3))
    assert captured[1]["temperature"] == 0.3
