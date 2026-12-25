
from pathlib import Path
from decimal import Decimal

from pydantic import Field
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict
)


BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):

    app_name: str = "Vision API"

    app_version: str = "1.0.0"

    app_env: str = "development"

    api_prefix: str = "/api/v1"

    cors_origins: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000"
    ]

    app_timezone: str = "Asia/Bangkok"

    parking_free_minutes: int = Field(
        default=120,
        ge=0
    )

    parking_hourly_rate: Decimal = Field(
        default=Decimal("20.00"),
        ge=0
    )

    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()
