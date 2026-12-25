
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException

from sqlalchemy import text
from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError

from app.db.session import get_db
from app.core.config import settings


router = APIRouter(
    prefix="/health",
    tags=["Health"]
)


@router.get("")
def health_check():

    return {
        "status": "ok",
        "application": settings.app_name,
        "version": settings.app_version,
        "environment": settings.app_env,
        "timestamp": datetime.now(timezone.utc)
    }


@router.get("/database")
def database_health_check(
    db: Session = Depends(get_db)
):

    try:

        result = db.execute(
            text("SELECT 1")
        ).scalar_one()

        return {
            "status": "ok",
            "database": "connected",
            "result": result,
            "timestamp": datetime.now(timezone.utc)
        }

    except SQLAlchemyError:

        raise HTTPException(
            status_code=503,
            detail="Database unavailable"
        )
