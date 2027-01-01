
from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Request,
    UploadFile,
    status
)

from app.core.recognition_lock import (
    recognition_operation_lock
)

from app.schemas.recognition_control import (
    RecognitionStatus
)

from app.schemas.video_api import (
    VideoResponse,
    VideoListResponse,
    VideoUploadResponse,
    VideoDeleteResponse
)

from app.services.video_storage import (
    VideoStorageService,
    VideoStorageError,
    VideoTooLargeError,
    VideoNotFoundError
)


router = APIRouter(
    prefix="/videos",
    tags=["Video Management"]
)


ACTIVE_STATUSES = {
    RecognitionStatus.STARTING,
    RecognitionStatus.RUNNING,
    RecognitionStatus.STOPPING
}


def get_video_storage() -> VideoStorageService:

    return VideoStorageService()


def handle_storage_error(
    exc: VideoStorageError
) -> HTTPException:

    if isinstance(
        exc,
        VideoTooLargeError
    ):

        status_code = 413

    elif isinstance(
        exc,
        VideoNotFoundError
    ):

        status_code = status.HTTP_404_NOT_FOUND

    else:

        status_code = (
            status.HTTP_422_UNPROCESSABLE_CONTENT
        )

    return HTTPException(
        status_code=status_code,
        detail=str(exc)
    )


# List Videos

@router.get(
    "",
    response_model=VideoListResponse
)
def list_videos(
    storage: VideoStorageService = Depends(
        get_video_storage
    )
):

    return storage.list_videos()


# Upload Video

@router.post(
    "/upload",
    response_model=VideoUploadResponse,
    status_code=status.HTTP_201_CREATED
)
def upload_video(
    file: UploadFile = File(...),
    storage: VideoStorageService = Depends(
        get_video_storage
    )
):

    try:

        video = storage.upload_video(
            filename=file.filename or "",
            file=file.file
        )

        return VideoUploadResponse(
            message="Video uploaded successfully",
            video=video
        )

    except VideoStorageError as exc:

        raise handle_storage_error(exc) from exc

    finally:

        file.file.close()


# Get Video

@router.get(
    "/{filename}",
    response_model=VideoResponse
)
def get_video(
    filename: str,
    storage: VideoStorageService = Depends(
        get_video_storage
    )
):

    try:

        return storage.get_video(
            filename
        )

    except VideoStorageError as exc:

        raise handle_storage_error(exc) from exc


# Delete Video

@router.delete(
    "/{filename}",
    response_model=VideoDeleteResponse
)
def delete_video(
    filename: str,
    request: Request,
    storage: VideoStorageService = Depends(
        get_video_storage
    )
):

    manager = (
        request.app.state.recognition_manager
    )

    try:

        with recognition_operation_lock:

            video = storage.get_video(
                filename
            )

            session = manager.get_status()

            if (
                session.status in ACTIVE_STATUSES
                and session.source is not None
                and session.source.strip()
                == video.filename
            ):

                raise HTTPException(
                    status_code=(
                        status.HTTP_409_CONFLICT
                    ),
                    detail=(
                        "Video is currently being used "
                        "by an active recognition session"
                    )
                )

            deleted_filename = storage.delete_video(
                video.filename
            )

        return VideoDeleteResponse(
            message="Video deleted successfully",
            filename=deleted_filename
        )

    except VideoStorageError as exc:

        raise handle_storage_error(exc) from exc
