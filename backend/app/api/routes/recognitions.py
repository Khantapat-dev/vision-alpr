
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query
)

from sqlalchemy import select, func
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models import RecognitionEventModel

from app.schemas.recognition_event import CameraDirection

from app.schemas.recognition_api import (
    RecognitionCreate,
    RecognitionProcessResponse,
    RecognitionListResponse
)

from app.services.parking_session_service import (
    ParkingSessionService
)

from datetime import datetime, timezone

from starlette.concurrency import run_in_threadpool

from app.realtime.manager import manager


router = APIRouter(
    prefix="/recognitions",
    tags=["Recognitions"]
)

service = ParkingSessionService()


@router.post(
    "",
    response_model=RecognitionProcessResponse
)

@router.post(
    "",
    response_model=RecognitionProcessResponse
)
async def create_recognition(
    payload: RecognitionCreate
):

    try:

        result = await run_in_threadpool(
            service.process_event,
            payload.to_event()
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=422,
            detail=str(exc)
        ) from exc

    if result.session_changed:

        await manager.broadcast({
            "type": "parking.session_changed",
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "data": {
                "event_id": str(result.event_id),
                "action": result.action.value,
                "session_id": str(result.session_id),
                "plate": payload.plate,
                "province": payload.province,
                "parking_fee": (
                    str(result.parking_fee)
                    if result.parking_fee is not None
                    else None
                )
            }
        })

    return result


@router.get(
    "",
    response_model=RecognitionListResponse
)
def get_recognitions(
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

    direction: CameraDirection | None = None,

    camera_id: str | None = None
):

    conditions = []

    if search:

        conditions.append(
            RecognitionEventModel.plate.contains(
                search.strip(),
                autoescape=True
            )
        )

    if direction:

        conditions.append(
            RecognitionEventModel.direction
            == direction.value
        )

    if camera_id:

        conditions.append(
            RecognitionEventModel.camera_id
            == camera_id
        )

    total = db.scalar(
        select(func.count())
        .select_from(RecognitionEventModel)
        .where(*conditions)
    )

    statement = (
        select(RecognitionEventModel)
        .where(*conditions)
        .order_by(
            RecognitionEventModel.detected_at.desc(),
            RecognitionEventModel.id.desc()
        )
        .offset((page - 1) * page_size)
        .limit(page_size)
    )

    items = db.scalars(statement).all()

    return {
        "items": items,
        "total": total,
        "page": page,
        "page_size": page_size
    }
