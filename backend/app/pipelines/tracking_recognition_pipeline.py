
from time import perf_counter

import numpy as np

from app.services.plate_tracker import (
    PlateTrackingService
)

from app.services.paddle_ocr import (
    PaddleOCRService
)

from app.services.ocr_scheduler import (
    OCRScheduler
)

from app.core.recognition_validation import (
    RecognitionInput,
    validate_recognition
)

from app.schemas.tracking_recognition import (
    TrackedRecognition,
    TrackingRecognitionResult
)

from app.services.plate_consensus import (
    PlateConsensusService
)


class TrackingRecognitionPipeline:

    def __init__(
        self,
        tracker: PlateTrackingService,
        ocr: PaddleOCRService,
        scheduler: OCRScheduler,
        consensus: PlateConsensusService | None = None
    ):

        self.tracker = tracker
        self.ocr = ocr
        self.scheduler = scheduler

        self.consensus = (
            consensus or PlateConsensusService()
        )

        self.frame_number = 0
        
    def process(
        self,
        image: np.ndarray
    ) -> TrackingRecognitionResult:

        pipeline_start = perf_counter()

        # 1. Detection + Tracking

        tracking_result = self.tracker.track(image)

        self.frame_number += 1

        frame_number = self.frame_number

        observations = []

        total_ocr_ms = 0.0

        total_validation_ms = 0.0

        # 2. Process each tracked plate

        for track in tracking_result.tracks:

            observation_start = perf_counter()

            decision = self.scheduler.evaluate(
                track=track,
                frame_number=frame_number
            )

            # 3. Skip unnecessary OCR

            if not decision.should_recognize:

                observations.append(
                    TrackedRecognition(
                        frame_number=frame_number,
                        track=track,
                        decision=decision,
                        consensus=self.consensus.evaluate(
                            track.track_id
                        ),
                        processing_ms=(
                            perf_counter()
                            - observation_start
                        ) * 1000
                    )
                )

                continue

            # 4. Execute OCR

            self.scheduler.record_attempt(
                track_id=track.track_id,
                frame_number=frame_number
            )

            ocr_result = self.ocr.recognize(
                track.crop
            )

            total_ocr_ms += (
                ocr_result.processing_ms
            )

            # 5. Validate recognition

            validation_start = perf_counter()

            recognition = validate_recognition(
                RecognitionInput(
                    raw_plate=ocr_result.plate,
                    raw_province=ocr_result.province,
                    plate_confidence=(
                        ocr_result.plate_confidence
                    ),
                    province_confidence=(
                        ocr_result.province_confidence
                    )
                )
            )

            total_validation_ms += (
                perf_counter() - validation_start
            ) * 1000

            # 6. Update scheduler state

            self.scheduler.record_result(
                track_id=track.track_id,
                status=recognition.status
            )

            # Update multi-frame consensus

            consensus_result = self.consensus.observe(
                track_id=track.track_id,
                frame_number=frame_number,
                recognition=recognition
            )

            # 7. Store observation

            observations.append(
                TrackedRecognition(
                    frame_number=frame_number,
                    track=track,
                    decision=decision,
                    ocr=ocr_result,
                    recognition=recognition,
                    consensus=consensus_result,
                    processing_ms=(
                        perf_counter()
                        - observation_start
                    ) * 1000
                )
            )

        total_ms = (
            perf_counter() - pipeline_start
        ) * 1000

        return TrackingRecognitionResult(
            frame_number=frame_number,
            observations=observations,
            tracking_ms=tracking_result.processing_ms,
            ocr_ms=total_ocr_ms,
            validation_ms=total_validation_ms,
            total_ms=total_ms
        )
