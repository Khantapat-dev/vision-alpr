
from pathlib import Path
from decimal import Decimal

from pydantic import Field
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict
)


BACKEND_DIR = Path(__file__).resolve().parents[2]

PROJECT_DIR = BACKEND_DIR.parent


class Settings(BaseSettings):

    # Application Configuration

    app_name: str = "Vision API"

    app_version: str = "1.0.0"

    app_env: str = "development"

    api_prefix: str = "/api/v1"

    cors_origins: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000"
    ]

    app_timezone: str = "Asia/Bangkok"

    # Parking Configuration

    parking_free_minutes: int = Field(
        default=120,
        ge=0
    )

    parking_hourly_rate: Decimal = Field(
        default=Decimal("20.00"),
        ge=0
    )

    # Recognition Configuration

    recognition_model_path: Path = (
        PROJECT_DIR
        / "weights"
        / "license-plate-finetune-v1n.pt"
    )

    recognition_video_dir: Path = (
        PROJECT_DIR
        / "samples"
        / "videos"
    )

    recognition_ocr_device: str = "cpu"

    recognition_frame_interval: int = Field(
        default=5,
        ge=1
    )

    recognition_cooldown_seconds: int = Field(
        default=30,
        ge=0
    )

    recognition_location: str = "Main Gate"

    recognition_api_url: str = (
        "http://127.0.0.1:8000/api/v1"
    )

    recognition_api_timeout: float = Field(
        default=10.0,
        gt=0
    )

    # Video Upload Configuration

    video_max_upload_size_mb: int = Field(
        default=100,
        gt=0
    )

    @property
    def video_max_upload_size_bytes(self) -> int:

        return (
            self.video_max_upload_size_mb
            * 1024
            * 1024
        )

        # Live Streaming Configuration

    streaming_max_fps: int = Field(
        default=15,
        ge=1,
        le=60
    )

    streaming_jpeg_quality: int = Field(
        default=80,
        ge=1,
        le=100
    )

    streaming_max_width: int = Field(
        default=1280,
        gt=0
    )

    streaming_poll_interval: float = Field(
        default=0.05,
        gt=0
    )

    @property
    def streaming_frame_interval(self) -> float:

        return 1.0 / self.streaming_max_fps

    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()
