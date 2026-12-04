from typing import Any, Sequence

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable


class ScriptedChatModel(BaseChatModel):
    """Deterministic fake BaseChatModel returning scripted AIMessage turns."""

    scripted_responses: list[AIMessage]
    captured_invocations: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted-test"

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, BaseMessage]:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise NotImplementedError("Use async invocation")

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.captured_invocations.append(list(messages))
        idx = len(self.captured_invocations) - 1
        msg = self.scripted_responses[idx] if idx < len(self.scripted_responses) else AIMessage(content="Done.")
        return ChatResult(generations=[ChatGeneration(message=msg)])
