
from dataclasses import dataclass

from app.schemas.detection import PlateDetection
from app.schemas.ocr import OCRResult

from app.core.recognition_validation import (
    RecognitionResult,
    RecognitionStatus
)


@dataclass
class RecognizedPlate:

    detection: PlateDetection
    ocr: OCRResult
    recognition: RecognitionResult

    processing_ms: float

    @property
    def is_accepted(self) -> bool:
        return self.recognition.is_accepted


@dataclass
class RecognitionPipelineResult:

    plates: list[RecognizedPlate]

    detection_ms: float
    ocr_ms: float
    validation_ms: float
    total_ms: float

    @property
    def total(self) -> int:
        return len(self.plates)

    @property
    def accepted(self) -> list[RecognizedPlate]:

        return [
            item for item in self.plates
            if item.recognition.status
            == RecognitionStatus.ACCEPTED
        ]

    @property
    def retry(self) -> list[RecognizedPlate]:

        return [
            item for item in self.plates
            if item.recognition.status
            == RecognitionStatus.RETRY
        ]

    @property
    def rejected(self) -> list[RecognizedPlate]:

        return [
            item for item in self.plates
            if item.recognition.status
            == RecognitionStatus.REJECTED
        ]
