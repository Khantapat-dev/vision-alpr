
from dataclasses import dataclass
from enum import Enum
from math import isfinite

from app.core.plate_validation import (
    validate_plate
)

from app.core.province_correction import (
    correct_province
)


MIN_PLATE_CONFIDENCE = 0.80
MIN_PROVINCE_CONFIDENCE = 0.70


class RecognitionStatus(str, Enum):

    ACCEPTED = "accepted"
    RETRY = "retry"
    REJECTED = "rejected"


@dataclass(frozen=True)
class RecognitionInput:

    raw_plate: str
    raw_province: str
    plate_confidence: float
    province_confidence: float


@dataclass(frozen=True)
class RecognitionResult:

    raw_plate: str
    raw_province: str

    plate: str
    province: str | None

    plate_confidence: float
    province_confidence: float
    province_similarity: float

    plate_valid: bool
    province_status: str

    status: RecognitionStatus
    reason: str

    @property
    def is_accepted(self) -> bool:

        return (
            self.status
            == RecognitionStatus.ACCEPTED
        )

    @property
    def plate_key(self) -> str | None:

        if not self.is_accepted:
            return None

        if not self.province:
            return None

        return f"{self.plate}:{self.province}"


def is_valid_confidence(value: float) -> bool:

    return (
        isfinite(value)
        and 0.0 <= value <= 1.0
    )


def validate_recognition(
    data: RecognitionInput
) -> RecognitionResult:

    plate_result = validate_plate(
        data.raw_plate
    )

    province_result = correct_province(
        data.raw_province
    )

    status = RecognitionStatus.ACCEPTED
    reason = "recognition_accepted"

    if not (
        is_valid_confidence(data.plate_confidence)
        and is_valid_confidence(data.province_confidence)
    ):

        status = RecognitionStatus.REJECTED
        reason = "invalid_confidence"

    elif not plate_result.is_valid:

        status = RecognitionStatus.REJECTED
        reason = plate_result.reason

    elif data.plate_confidence < MIN_PLATE_CONFIDENCE:

        status = RecognitionStatus.RETRY
        reason = "low_plate_confidence"

    elif province_result.province is None:

        status = RecognitionStatus.RETRY
        reason = "unknown_province"

    elif (
        data.province_confidence
        < MIN_PROVINCE_CONFIDENCE
    ):

        status = RecognitionStatus.RETRY
        reason = "low_province_confidence"

    return RecognitionResult(
        raw_plate=data.raw_plate,
        raw_province=data.raw_province,

        plate=plate_result.normalized_text,
        province=province_result.province,

        plate_confidence=data.plate_confidence,
        province_confidence=data.province_confidence,
        province_similarity=province_result.similarity,

        plate_valid=plate_result.is_valid,
        province_status=province_result.status,

        status=status,
        reason=reason
    )
