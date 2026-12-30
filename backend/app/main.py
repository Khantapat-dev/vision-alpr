
import asyncio
import logging

from contextlib import asynccontextmanager

from fastapi import FastAPI

from fastapi.middleware.cors import (
    CORSMiddleware
)

from app.core.config import settings

from app.api.router import api_router

from app.services.recognition_manager import (
    RecognitionManager
)


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    # --------------------------------------------------
    # Application Startup
    # --------------------------------------------------

    recognition_manager = RecognitionManager()

    app.state.recognition_manager = (
        recognition_manager
    )

    logger.info(
        "Recognition manager initialized"
    )

    try:

        yield

    finally:

        # --------------------------------------------------
        # Application Shutdown
        # --------------------------------------------------

        logger.info(
            "Shutting down recognition manager"
        )

        shutdown_success = await asyncio.to_thread(
            recognition_manager.shutdown,
            timeout=15.0
        )

        if shutdown_success:

            logger.info(
                "Recognition manager stopped successfully"
            )

        else:

            logger.warning(
                "Recognition worker did not stop "
                "within the shutdown timeout"
            )


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Automatic License Plate Recognition "
        "and Parking Management System"
    ),
    lifespan=lifespan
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


@app.get("/")
def root():

    return {
        "application": settings.app_name,
        "version": settings.app_version,
        "status": "running",
        "documentation": "/docs"
    }
