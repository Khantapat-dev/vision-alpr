
from dataclasses import dataclass
from enum import Enum

import numpy as np

from app.schemas.tracking_recognition import (
    TrackingRecognitionResult
)


class RunnerStatus(str, Enum):

    IDLE = "idle"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class RunnerFrame:

    frame_number: int

    frame: np.ndarray

    annotated_frame: np.ndarray

    recognition: TrackingRecognitionResult

    processing_ms: float

    fps: float
