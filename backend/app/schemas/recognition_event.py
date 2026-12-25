
from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class CameraDirection(str, Enum):
    ENTRY = "entry"
    EXIT = "exit"


@dataclass(frozen=True)
class CameraConfig:

    camera_id: str
    location: str
    direction: CameraDirection


@dataclass(frozen=True)
class RecognitionEvent:

    event_id: str

    camera_id: str
    location: str
    direction: CameraDirection

    track_id: int
    frame_number: int

    plate: str
    province: str
    plate_key: str

    plate_votes: int
    province_votes: int

    detected_at: datetime
