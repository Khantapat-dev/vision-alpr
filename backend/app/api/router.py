
from fastapi import APIRouter
from app.api.routes import streaming
from app.api.routes import recognition_overlay
from app.api.routes import recognition_ocr

from app.api.routes.health import (
    router as health_router
)

from app.api.routes.recognitions import (
    router as recognition_router
)

from app.api.routes.parking import (
    router as parking_router
)

from app.api.routes.cameras import (
    router as camera_router
)

from app.api.routes.websocket import (
    router as websocket_router
)

from app.api.routes.recognition_control import (
    router as recognition_control_router
)

from app.api.routes.videos import (
    router as video_router
)


api_router = APIRouter()

api_router.include_router(health_router)
api_router.include_router(recognition_router)
api_router.include_router(parking_router)
api_router.include_router(camera_router)
api_router.include_router(websocket_router)
api_router.include_router(recognition_control_router)
api_router.include_router(video_router)
api_router.include_router(streaming.router)
api_router.include_router(recognition_overlay.router)
api_router.include_router(recognition_ocr.router)
