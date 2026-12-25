
from typing import Annotated

from fastapi import APIRouter, Depends

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models import Camera

from app.schemas.camera_api import CameraResponse


router = APIRouter(
    prefix="/cameras",
    tags=["Cameras"]
)


@router.get(
    "",
    response_model=list[CameraResponse]
)
def get_cameras(
    db: Annotated[Session, Depends(get_db)]
):

    statement = (
        select(Camera)
        .order_by(Camera.id)
    )

    return db.scalars(statement).all()
