
from enum import Enum
from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field

from app.core.config import settings
from app.schemas.recognition_event import CameraDirection


class RecognitionStatus(str, Enum):

    IDLE = "idle"

    STARTING = "starting"

    RUNNING = "running"

    STOPPING = "stopping"

    STOPPED = "stopped"

    COMPLETED = "completed"

    FAILED = "failed"


class RecognitionSourceType(str, Enum):

    VIDEO = "video"

    WEBCAM = "webcam"


class RecognitionStartRequest(BaseModel):

    source_type: RecognitionSourceType = (
        RecognitionSourceType.VIDEO
    )

    source: str = Field(
        min_length=1,
        max_length=255
    )

    direction: CameraDirection = (
        CameraDirection.ENTRY
    )

    frame_interval: int = Field(
        default=settings.recognition_frame_interval,
        ge=1
    )

    publish: bool = True


class RecognitionMetrics(BaseModel):

    processed_frames: int = 0

    source_fps: float = 0.0

    actual_fps: float = 0.0

    processing_ms: float = 0.0

    elapsed_seconds: float = 0.0

    tracked_plates: int = 0

    confirmed_tracks: int = 0

    total_events: int = 0

    published_events: int = 0

    failed_events: int = 0


class RecognitionStatusResponse(BaseModel):

    session_id: UUID | None = None

    status: RecognitionStatus = (
        RecognitionStatus.IDLE
    )

    source_type: RecognitionSourceType | None = None

    source: str | None = None

    direction: CameraDirection | None = None

    frame_interval: int | None = None

    publish: bool = False

    started_at: datetime | None = None

    finished_at: datetime | None = None

    metrics: RecognitionMetrics = Field(
        default_factory=RecognitionMetrics
    )

    error: str | None = None


class RecognitionControlResponse(BaseModel):

    message: str

    session: RecognitionStatusResponse
