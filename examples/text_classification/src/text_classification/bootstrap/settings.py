from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Runtime settings for inference."""

    model_config = SettingsConfigDict(str_strip_whitespace=True, frozen=True)

    model_uri: str = Field(default=..., min_length=1)
