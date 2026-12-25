
from fastapi import FastAPI

from fastapi.middleware.cors import (
    CORSMiddleware
)

from app.core.config import settings
from app.api.router import api_router


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Automatic License Plate Recognition "
        "and Parking Management System"
    )
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


app.include_router(
    api_router,
    prefix=settings.api_prefix
)


@app.get("/", tags=["Root"])
def root():

    return {
        "application": settings.app_name,
        "version": settings.app_version,
        "status": "running",
        "documentation": "/docs"
    }
