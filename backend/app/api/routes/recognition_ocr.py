from uuid import UUID

from fastapi import (
    APIRouter,
    HTTPException,
    Query,
    Request,
    Response
)

from app.schemas.ocr_result import OCRResultsSnapshot


router = APIRouter(
    prefix="/recognition",
    tags=["Recognition OCR"]
)


@router.get(
    "/ocr-results",
    response_model=OCRResultsSnapshot
)
def get_ocr_results(
    request: Request,
    response: Response,
    session_id: UUID = Query(...)
) -> OCRResultsSnapshot:

    manager = request.app.state.recognition_manager

    snapshot = manager.get_ocr_results(session_id)

    if snapshot is None:
        raise HTTPException(
            status_code=404,
            detail="OCR results session is not available"
        )

    response.headers["Cache-Control"] = "no-store"

    return snapshot
