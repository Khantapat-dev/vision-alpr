
from uuid import UUID

from fastapi import (
    APIRouter,
    HTTPException,
    Query,
    Request,
    Response
)

from app.schemas.detection_metadata import (
    DetectionSnapshot
)

from app.schemas.overlay import OverlayOptions

from app.services.recognition_manager import (
    RecognitionManager
)


router = APIRouter(
    prefix="/recognition",
    tags=["Recognition Overlay"]
)


def get_manager(
    request: Request
) -> RecognitionManager:

    return request.app.state.recognition_manager


@router.get(
    "/detections",
    response_model=DetectionSnapshot
)
def get_detections(
    request: Request,
    response: Response,
    session_id: UUID = Query(...)
) -> DetectionSnapshot:

    manager = get_manager(request)

    snapshot = manager.get_detection_snapshot(
        session_id=session_id
    )

    if snapshot is None:

        raise HTTPException(
            status_code=404,
            detail="Detection snapshot is not available"
        )

    response.headers["Cache-Control"] = "no-store"

    return snapshot


@router.get(
    "/overlay",
    response_model=OverlayOptions
)
def get_overlay_options(
    request: Request,
    response: Response
) -> OverlayOptions:

    manager = get_manager(request)

    response.headers["Cache-Control"] = "no-store"

    return manager.get_overlay_options()


@router.put(
    "/overlay",
    response_model=OverlayOptions
)
def update_overlay_options(
    request: Request,
    options: OverlayOptions
) -> OverlayOptions:

    manager = get_manager(request)

    return manager.update_overlay_options(
        options
    )


@router.post(
    "/overlay/reset",
    response_model=OverlayOptions
)
def reset_overlay_options(
    request: Request
) -> OverlayOptions:

    manager = get_manager(request)

    return manager.reset_overlay_options()
