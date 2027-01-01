
from uuid import UUID

from fastapi import (
    APIRouter,
    HTTPException,
    Request
)

from fastapi.responses import (
    Response,
    StreamingResponse
)

from app.core.config import settings

from app.services.recognition_manager import (
    RecognitionManager
)

from app.services.mjpeg_stream import (
    MJPEG_MEDIA_TYPE,
    generate_mjpeg_stream
)


router = APIRouter(
    prefix="/recognition/stream",
    tags=["Live Streaming"]
)


NO_CACHE_HEADERS = {
    "Cache-Control": (
        "no-store, no-cache, "
        "must-revalidate, max-age=0"
    ),
    "Pragma": "no-cache",
    "Expires": "0"
}


def get_manager(
    request: Request
) -> RecognitionManager:

    return request.app.state.recognition_manager


# --------------------------------------------------
# MJPEG Live Stream
# --------------------------------------------------

@router.get("")
async def get_live_stream(
    request: Request,
    session_id: UUID | None = None
):

    manager = get_manager(request)

    snapshot = manager.get_stream_snapshot()

    if snapshot.session_id is None:

        raise HTTPException(
            status_code=404,
            detail="No recognition session available"
        )

    if (
        session_id is not None
        and session_id != snapshot.session_id
    ):

        raise HTTPException(
            status_code=404,
            detail="Recognition session not found"
        )

    if (
        not snapshot.active
        and snapshot.frame is None
    ):

        raise HTTPException(
            status_code=404,
            detail="No streaming frames available"
        )

    return StreamingResponse(
        generate_mjpeg_stream(
            manager=manager,
            session_id=snapshot.session_id
        ),
        media_type=MJPEG_MEDIA_TYPE,
        headers={
            **NO_CACHE_HEADERS,
            "X-Accel-Buffering": "no"
        }
    )


# --------------------------------------------------
# Latest JPEG Frame
# --------------------------------------------------

@router.get("/frame")
async def get_latest_frame(
    request: Request,
    session_id: UUID | None = None
):

    manager = get_manager(request)

    snapshot = manager.get_stream_snapshot()

    if (
        session_id is not None
        and session_id != snapshot.session_id
    ):

        raise HTTPException(
            status_code=404,
            detail="Recognition session not found"
        )

    frame = snapshot.frame

    if frame is None:

        raise HTTPException(
            status_code=404,
            detail="No streaming frame available"
        )

    return Response(
        content=frame.jpeg_bytes,
        media_type="image/jpeg",
        headers={
            **NO_CACHE_HEADERS,
            "X-Session-ID": str(frame.session_id),
            "X-Frame-Number": str(frame.frame_number),
            "X-Frame-Sequence": str(frame.sequence)
        }
    )


# --------------------------------------------------
# Streaming Status
# --------------------------------------------------

@router.get("/status")
async def get_stream_status(
    request: Request
):

    manager = get_manager(request)

    snapshot = manager.get_stream_snapshot()

    frame = snapshot.frame

    return {
        "session_id": snapshot.session_id,
        "active": snapshot.active,
        "has_frame": frame is not None,
        "sequence": (
            frame.sequence
            if frame is not None
            else 0
        ),
        "frame_number": (
            frame.frame_number
            if frame is not None
            else 0
        ),
        "width": (
            frame.width
            if frame is not None
            else None
        ),
        "height": (
            frame.height
            if frame is not None
            else None
        ),
        "max_fps": settings.streaming_max_fps,
        "jpeg_quality": (
            settings.streaming_jpeg_quality
        )
    }
