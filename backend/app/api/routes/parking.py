
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, Depends, Query

from sqlalchemy import select, func
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models import ParkingSession

from app.schemas.parking_api import (
    ParkingStatus,
    ParkingSessionResponse,
    ParkingSessionListResponse,
    ParkingSummaryResponse
)

from app.services.parking_fee_service import (
    ParkingFeeService
)


router = APIRouter(
    prefix="/parking",
    tags=["Parking"]
)

fee_service = ParkingFeeService()


def serialize_session(
    parking: ParkingSession,
    now: datetime
) -> ParkingSessionResponse:

    end_at = parking.exit_at or max(
        now,
        parking.entry_at
    )

    fee = fee_service.calculate(
        entry_at=parking.entry_at,
        exit_at=end_at
    )

    estimated_fee = (
        parking.parking_fee
        if parking.status == "completed"
        else fee.parking_fee
    )

    remark = None

    if estimated_fee > 0:

        if parking.status == "active":

            remark = (
                f"ค่าจอดปัจจุบัน "
                f"{estimated_fee:.2f} บาท"
            )

        else:

            remark = (
                f"ค่าจอด {estimated_fee:.2f} บาท"
            )

    return ParkingSessionResponse(
        id=parking.id,
        plate=parking.plate,
        province=parking.province,
        plate_key=parking.plate_key,
        location=parking.location,
        entry_at=parking.entry_at,
        exit_at=parking.exit_at,
        status=parking.status,
        duration_minutes=int(fee.duration_minutes),
        parking_fee=parking.parking_fee,
        estimated_fee=estimated_fee,
        remark=remark
    )


@router.get(
    "/sessions",
    response_model=ParkingSessionListResponse
)
def get_parking_sessions(
    db: Annotated[Session, Depends(get_db)],

    page: int = Query(default=1, ge=1),

    page_size: int = Query(
        default=20,
        ge=1,
        le=100
    ),

    search: str | None = Query(
        default=None,
        max_length=100
    ),

    status: ParkingStatus | None = None
):

    conditions = []

    if search:

        conditions.append(
            ParkingSession.plate.contains(
                search.strip(),
                autoescape=True
            )
        )

    if status:

        conditions.append(
            ParkingSession.status == status
        )

    total = db.scalar(
        select(func.count())
        .select_from(ParkingSession)
        .where(*conditions)
    )

    statement = (
        select(ParkingSession)
        .where(*conditions)
        .order_by(
            ParkingSession.entry_at.desc(),
            ParkingSession.id.desc()
        )
        .offset((page - 1) * page_size)
        .limit(page_size)
    )

    sessions = db.scalars(statement).all()

    now = datetime.now(timezone.utc)

    items = [
        serialize_session(parking, now)
        for parking in sessions
    ]

    return {
        "items": items,
        "total": total,
        "page": page,
        "page_size": page_size
    }


@router.get(
    "/summary",
    response_model=ParkingSummaryResponse
)
def get_parking_summary(
    db: Annotated[Session, Depends(get_db)]
):

    now = datetime.now(timezone.utc)

    free_deadline = now - timedelta(
        minutes=fee_service.free_minutes
    )

    statement = select(

        func.count().label("total_sessions"),

        func.count().filter(
            ParkingSession.status == "active"
        ).label("active_sessions"),

        func.count().filter(
            ParkingSession.status == "completed"
        ).label("completed_sessions"),

        func.count().filter(
            ParkingSession.status == "active",
            ParkingSession.entry_at < free_deadline
        ).label("overtime_sessions"),

        func.coalesce(
            func.sum(
                ParkingSession.parking_fee
            ).filter(
                ParkingSession.status == "completed"
            ),
            Decimal("0.00")
        ).label("total_parking_fee")
    ).select_from(ParkingSession)

    result = db.execute(
        statement
    ).mappings().one()

    return dict(result)
