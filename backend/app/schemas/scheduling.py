
from dataclasses import dataclass
from enum import Enum


class SchedulingReason(str, Enum):

    READY = "ready"

    LOW_CONFIDENCE = "low_confidence"

    SMALL_CROP = "small_crop"

    LOW_SHARPNESS = "low_sharpness"

    FRAME_INTERVAL = "frame_interval"

    MAX_ATTEMPTS = "max_attempts"


@dataclass(frozen=True)
class OCRSchedulingConfig:

    min_confidence: float = 0.65

    min_width: int = 80

    min_height: int = 30

    min_sharpness: float = 80.0

    frame_interval: int = 5

    max_attempts: int = 15

    def __post_init__(self):

        if not 0 <= self.min_confidence <= 1:
            raise ValueError("Invalid confidence")

        if self.min_width <= 0 or self.min_height <= 0:
            raise ValueError("Invalid crop size")

        if self.min_sharpness < 0:
            raise ValueError("Invalid sharpness")

        if self.frame_interval < 1:
            raise ValueError("Invalid frame interval")

        if self.max_attempts < 1:
            raise ValueError("Invalid max attempts")


@dataclass
class TrackOCRState:

    track_id: int

    attempts: int = 0

    last_ocr_frame: int | None = None

    accepted: int = 0

    retry: int = 0

    rejected: int = 0


@dataclass(frozen=True)
class SchedulingDecision:

    track_id: int

    should_recognize: bool

    reason: SchedulingReason
