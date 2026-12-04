from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    llm_temperature: float | None = Field(default=None, ge=0.0, le=2.0)

    internal_shared_secret: str = ""
    allowed_image_hosts: str = "127.0.0.1,localhost"
    internal_tools_allowed_hosts: str = "127.0.0.1,localhost"

    max_image_bytes: int = Field(default=5_242_880, ge=1024, le=20_971_520)
    max_tool_steps: int = Field(default=5, ge=1, le=12)
    agent_timeout_seconds: float = Field(default=35.0, ge=5.0, le=120.0)
    tool_http_timeout_seconds: float = Field(default=10.0, ge=1.0, le=60.0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_request_timeout_seconds: float | None = Field(default=12.0, gt=0.0, le=120.0)

    def allowed_image_host_set(self) -> set[str]:
        return {h.strip().lower() for h in self.allowed_image_hosts.split(",") if h.strip()}

    def allowed_tools_host_set(self) -> set[str]:
        return {h.strip().lower() for h in self.internal_tools_allowed_hosts.split(",") if h.strip()}


@lru_cache
def get_settings() -> Settings:
    return Settings()
