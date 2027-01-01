from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.consensus import ConsensusStatus


class OCRVoteCandidate(BaseModel):

    model_config = ConfigDict(frozen=True)

    value: str
    votes: int = Field(ge=0)
    total_votes: int = Field(ge=0)
    ratio: float = Field(ge=0, le=1)
    is_tied: bool
    is_confirmed: bool


class LiveOCRResult(BaseModel):

    model_config = ConfigDict(frozen=True)

    track_id: int = Field(ge=0)
    frame_number: int = Field(ge=1)

    raw_plate: str
    raw_province: str

    detection_confidence: float = Field(ge=0, le=1)
    plate_confidence: float = Field(ge=0, le=1)
    province_confidence: float = Field(ge=0, le=1)

    sharpness: float = Field(ge=0, allow_inf_nan=False)
    ocr_ms: float = Field(ge=0, allow_inf_nan=False)

    validation_status: str | None = None

    consensus_status: ConsensusStatus = ConsensusStatus.PENDING

    plate_candidate: OCRVoteCandidate | None = None
    province_candidate: OCRVoteCandidate | None = None

    confirmed_plate: str | None = None
    confirmed_province: str | None = None

    total_observations: int = Field(default=0, ge=0)
    consensus_reason: str | None = None

    crop_base64: str | None = None
    crop_width: int = Field(default=0, ge=0)
    crop_height: int = Field(default=0, ge=0)


class OCRResultsSnapshot(BaseModel):

    model_config = ConfigDict(frozen=True)

    session_id: UUID
    results: tuple[LiveOCRResult, ...] = ()
