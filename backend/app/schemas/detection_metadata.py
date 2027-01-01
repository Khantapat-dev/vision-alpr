
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator
)

from app.schemas.consensus import ConsensusStatus


class DetectionBoundingBox(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        extra="forbid"
    )

    x1: int = Field(ge=0)

    y1: int = Field(ge=0)

    x2: int = Field(gt=0)

    y2: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_coordinates(self):

        if self.x2 <= self.x1:

            raise ValueError(
                "x2 must be greater than x1"
            )

        if self.y2 <= self.y1:

            raise ValueError(
                "y2 must be greater than y1"
            )

        return self


class DetectionMetadata(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        extra="forbid"
    )

    track_id: int = Field(ge=0)

    bbox: DetectionBoundingBox

    confidence: float = Field(
        ge=0.0,
        le=1.0
    )

    sharpness: float = Field(
        ge=0.0,
        allow_inf_nan=False
    )

    status: ConsensusStatus = (
        ConsensusStatus.PENDING
    )

    ocr_executed: bool = False


class DetectionSnapshot(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        extra="forbid"
    )

    session_id: UUID

    frame_number: int = Field(ge=1)

    width: int = Field(gt=0)

    height: int = Field(gt=0)

    detections: tuple[
        DetectionMetadata, ...
    ] = ()

    @property
    def total_detections(self) -> int:

        return len(self.detections)

    @property
    def confirmed_detections(self) -> int:

        return sum(
            detection.status
            == ConsensusStatus.CONFIRMED

            for detection in self.detections
        )

    @model_validator(mode="after")
    def validate_detections(self):

        track_ids = set()

        for detection in self.detections:

            if detection.track_id in track_ids:

                raise ValueError(
                    "Duplicate track ID in snapshot"
                )

            track_ids.add(
                detection.track_id
            )

            if (
                detection.bbox.x2 > self.width
                or detection.bbox.y2 > self.height
            ):

                raise ValueError(
                    "Bounding box exceeds frame dimensions"
                )

        return self
