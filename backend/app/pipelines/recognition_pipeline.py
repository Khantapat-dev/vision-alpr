
from time import perf_counter

import numpy as np

from app.services.plate_detector import (
    LicensePlateDetector
)

from app.services.paddle_ocr import (
    PaddleOCRService
)

from app.core.recognition_validation import (
    RecognitionInput,
    validate_recognition
)

from app.schemas.recognition import (
    RecognizedPlate,
    RecognitionPipelineResult
)


class RecognitionPipeline:

    def __init__(
        self,
        detector: LicensePlateDetector,
        ocr: PaddleOCRService
    ):

        self.detector = detector
        self.ocr = ocr

    def process(
        self,
        image: np.ndarray
    ) -> RecognitionPipelineResult:

        pipeline_start = perf_counter()

        detection_result = (
            self.detector.detect(image)
        )

        plates = []

        total_ocr_ms = 0.0
        total_validation_ms = 0.0

        for detection in detection_result.detections:

            plate_start = perf_counter()

            # Step 1: OCR

            ocr_result = self.ocr.recognize(
                detection.crop
            )

            total_ocr_ms += (
                ocr_result.processing_ms
            )

            # Step 2: Prepare recognition input

            recognition_input = RecognitionInput(
                raw_plate=ocr_result.plate,
                raw_province=ocr_result.province,
                plate_confidence=(
                    ocr_result.plate_confidence
                ),
                province_confidence=(
                    ocr_result.province_confidence
                )
            )

            # Step 3: Validate recognition

            validation_start = perf_counter()

            recognition_result = (
                validate_recognition(
                    recognition_input
                )
            )

            validation_ms = (
                perf_counter() - validation_start
            ) * 1000

            total_validation_ms += validation_ms

            plate_processing_ms = (
                perf_counter() - plate_start
            ) * 1000

            # Step 4: Combine results

            plates.append(
                RecognizedPlate(
                    detection=detection,
                    ocr=ocr_result,
                    recognition=recognition_result,
                    processing_ms=plate_processing_ms
                )
            )

        total_ms = (
            perf_counter() - pipeline_start
        ) * 1000

        return RecognitionPipelineResult(
            plates=plates,
            detection_ms=(
                detection_result.processing_ms
            ),
            ocr_ms=total_ocr_ms,
            validation_ms=total_validation_ms,
            total_ms=total_ms
        )
