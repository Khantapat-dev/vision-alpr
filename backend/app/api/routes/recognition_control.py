
from fastapi import (
    APIRouter,
    HTTPException,
    Request,
    status
)

from app.core.recognition_lock import (
    recognition_operation_lock
)

from app.schemas.recognition_control import (
    RecognitionStartRequest,
    RecognitionStatusResponse,
    RecognitionControlResponse
)

from app.services.recognition_manager import (
    RecognitionManager,
    RecognitionManagerError
)

from app.services.recognition_source import (
    RecognitionSourceError
)


router = APIRouter(
    prefix="/recognition",
    tags=["Recognition Control"]
)


def get_recognition_manager(
    request: Request
) -> RecognitionManager:

    return request.app.state.recognition_manager


@router.post(
    "/start",
    response_model=RecognitionControlResponse,
    status_code=status.HTTP_202_ACCEPTED
)
def start_recognition(
    payload: RecognitionStartRequest,
    request: Request
):

    manager = get_recognition_manager(
        request
    )

    try:

        with recognition_operation_lock:

            return manager.start(
                payload
            )

    except RecognitionSourceError as exc:

        raise HTTPException(
            status_code=(
                status.HTTP_422_UNPROCESSABLE_CONTENT
            ),
            detail=str(exc)
        ) from exc

    except RecognitionManagerError as exc:

        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc)
        ) from exc


@router.post(
    "/stop",
    response_model=RecognitionControlResponse
)
def stop_recognition(
    request: Request
):

    manager = get_recognition_manager(
        request
    )

    return manager.stop()


@router.get(
    "/status",
    response_model=RecognitionStatusResponse
)
def get_recognition_status(
    request: Request
):

    manager = get_recognition_manager(
        request
    )

    return manager.get_status()
