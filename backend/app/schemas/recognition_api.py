
from datetime import datetime
from decimal import Decimal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    AwareDatetime
)

from app.schemas.recognition_event import (
    RecognitionEvent,
    CameraDirection
)

from app.schemas.parking_result import ParkingAction


class RecognitionCreate(BaseModel):

    event_id: UUID

    camera_id: str = Field(min_length=1, max_length=100)
    location: str = Field(min_length=1, max_length=100)

    direction: CameraDirection

    track_id: int = Field(ge=0)
    frame_number: int = Field(ge=1)

    plate: str = Field(min_length=1, max_length=20)
    province: str = Field(min_length=1, max_length=100)
    plate_key: str = Field(min_length=1, max_length=150)

    plate_votes: int = Field(ge=1)
    province_votes: int = Field(ge=1)

    detected_at: AwareDatetime

    def to_event(self) -> RecognitionEvent:

        data = self.model_dump()

        data["event_id"] = str(self.event_id)

        return RecognitionEvent(**data)


class RecognitionResponse(BaseModel):

    model_config = ConfigDict(from_attributes=True)

    id: UUID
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
    created_at: datetime


class RecognitionProcessResponse(BaseModel):

    model_config = ConfigDict(from_attributes=True)

    event_id: UUID
    action: ParkingAction

    session_id: UUID | None = None
    parking_fee: Decimal | None = None

    session_changed: bool


class RecognitionListResponse(BaseModel):

    items: list[RecognitionResponse]
    total: int
    page: int
    page_size: int
