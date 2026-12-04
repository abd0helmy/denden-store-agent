class StoreAgentError(Exception):
    """Base for expected service-level failures."""


class LlmUnconfiguredError(StoreAgentError):
    """LLM provider/key missing or unsupported."""


class AgentTimeoutError(StoreAgentError):
    """Agent turn exceeded agent_timeout_seconds."""
