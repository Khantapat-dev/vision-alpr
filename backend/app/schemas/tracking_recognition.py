
from dataclasses import dataclass

from app.schemas.tracking import TrackedPlate
from app.schemas.scheduling import SchedulingDecision
from app.schemas.ocr import OCRResult

from app.core.recognition_validation import (
    RecognitionResult,
    RecognitionStatus
)

from app.schemas.consensus import ConsensusResult


@dataclass
class TrackedRecognition:

    frame_number: int

    track: TrackedPlate

    decision: SchedulingDecision

    ocr: OCRResult | None = None

    recognition: RecognitionResult | None = None

    processing_ms: float = 0.0

    consensus: ConsensusResult | None = None

    @property
    def track_id(self) -> int:

        return self.track.track_id

    @property
    def ocr_executed(self) -> bool:

        return self.ocr is not None

    @property
    def is_accepted(self) -> bool:

        return (
            self.recognition is not None
            and self.recognition.status
            == RecognitionStatus.ACCEPTED
        )

    @property
    def is_confirmed(self) -> bool:

        return (
            self.consensus is not None
            and self.consensus.is_confirmed
        )


@dataclass
class TrackingRecognitionResult:

    frame_number: int

    observations: list[TrackedRecognition]

    tracking_ms: float

    ocr_ms: float

    validation_ms: float

    total_ms: float

    @property
    def total(self) -> int:

        return len(self.observations)

    @property
    def recognized(self) -> list[TrackedRecognition]:

        return [
            item
            for item in self.observations
            if item.ocr_executed
        ]

    @property
    def skipped(self) -> list[TrackedRecognition]:

        return [
            item
            for item in self.observations
            if not item.ocr_executed
        ]

    @property
    def accepted(self) -> list[TrackedRecognition]:

        return [
            item
            for item in self.recognized
            if item.is_accepted
        ]

    @property
    def retry(self) -> list[TrackedRecognition]:

        return [
            item
            for item in self.recognized
            if item.recognition is not None
            and item.recognition.status
            == RecognitionStatus.RETRY
        ]

    @property
    def rejected(self) -> list[TrackedRecognition]:

        return [
            item
            for item in self.recognized
            if item.recognition is not None
            and item.recognition.status
            == RecognitionStatus.REJECTED
        ]

    @property
    def confirmed(self) -> list[TrackedRecognition]:

        return [
            item
            for item in self.observations
            if item.is_confirmed
        ]
