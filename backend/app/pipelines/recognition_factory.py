
from app.core.config import settings

from app.services.plate_tracker import (
    PlateTrackingService
)

from app.services.paddle_ocr import (
    PaddleOCRService
)

from app.services.ocr_scheduler import (
    OCRScheduler
)

from app.services.plate_consensus import (
    PlateConsensusService
)

from app.schemas.scheduling import (
    OCRSchedulingConfig
)

from app.pipelines.tracking_recognition_pipeline import (
    TrackingRecognitionPipeline
)


def create_recognition_pipeline(
    frame_interval: int | None = None
) -> TrackingRecognitionPipeline:

    # 1. Resolve configuration

    model_path = (
        settings.recognition_model_path
        .expanduser()
        .resolve()
    )

    interval = (
        frame_interval
        if frame_interval is not None
        else settings.recognition_frame_interval
    )

    # 2. Validate configuration

    if interval < 1:

        raise ValueError(
            "Frame interval must be at least 1"
        )

    if not model_path.is_file():

        raise FileNotFoundError(
            f"Recognition model not found: {model_path}"
        )

    # 3. Initialize plate tracker

    tracker = PlateTrackingService(
        model_path=model_path
    )

    # 4. Initialize OCR

    ocr = PaddleOCRService(
        device=settings.recognition_ocr_device
    )

    # 5. Initialize OCR scheduler

    scheduler = OCRScheduler(
        config=OCRSchedulingConfig(
            frame_interval=interval
        )
    )

    # 6. Initialize consensus service

    consensus = PlateConsensusService()

    # 7. Create recognition pipeline

    return TrackingRecognitionPipeline(
        tracker=tracker,
        ocr=ocr,
        scheduler=scheduler,
        consensus=consensus
    )
