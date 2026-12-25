
from datetime import datetime
from decimal import Decimal
from typing import Literal
from uuid import UUID

from pydantic import BaseModel


ParkingStatus = Literal["active", "completed"]


class ParkingSessionResponse(BaseModel):

    id: UUID

    plate: str
    province: str
    plate_key: str

    location: str

    entry_at: datetime
    exit_at: datetime | None

    status: ParkingStatus

    duration_minutes: int

    parking_fee: Decimal
    estimated_fee: Decimal

    remark: str | None


class ParkingSessionListResponse(BaseModel):

    items: list[ParkingSessionResponse]

    total: int
    page: int
    page_size: int


class ParkingSummaryResponse(BaseModel):

    total_sessions: int

    active_sessions: int
    completed_sessions: int

    overtime_sessions: int

    total_parking_fee: Decimal
