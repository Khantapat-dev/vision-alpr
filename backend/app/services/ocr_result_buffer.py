import base64
import logging

from collections import OrderedDict
from dataclasses import asdict
from threading import Lock
from uuid import UUID

import cv2

from app.schemas.consensus import ConsensusStatus
from app.schemas.recognition_runner import RunnerFrame
from app.schemas.ocr_result import (
    LiveOCRResult,
    OCRResultsSnapshot,
    OCRVoteCandidate
)


logger = logging.getLogger(__name__)


def encode_crop(crop):

    if crop is None or crop.size == 0:
        return None, 0, 0

    height, width = crop.shape[:2]

    # Limit preview dimensions and payload size.
    scale = min(1.0, 480 / max(width, height))

    if scale < 1.0:
        crop = cv2.resize(
            crop,
            (
                max(1, round(width * scale)),
                max(1, round(height * scale))
            ),
            interpolation=cv2.INTER_AREA
        )

    height, width = crop.shape[:2]

    success, encoded = cv2.imencode(
        ".jpg",
        crop,
        [cv2.IMWRITE_JPEG_QUALITY, 80]
    )

    if not success:
        return None, 0, 0

    return (
        base64.b64encode(encoded.tobytes()).decode("ascii"),
        width,
        height
    )


def build_ocr_result(observation, frame_number):

    ocr = observation.ocr

    if ocr is None:
        return None

    track = observation.track
    consensus = observation.consensus
    recognition = observation.recognition

    try:
        crop_base64, width, height = encode_crop(track.crop)
    except (cv2.error, ValueError, TypeError, AttributeError):
        logger.warning("Unable to encode OCR crop")
        crop_base64, width, height = None, 0, 0

    plate_candidate = None
    province_candidate = None

    if consensus is not None:

        if consensus.plate_candidate is not None:
            plate_candidate = OCRVoteCandidate(
                **asdict(consensus.plate_candidate)
            )

        if consensus.province_candidate is not None:
            province_candidate = OCRVoteCandidate(
                **asdict(consensus.province_candidate)
            )

    return LiveOCRResult(
        track_id=observation.track_id,
        frame_number=frame_number,

        raw_plate=ocr.plate,
        raw_province=ocr.province,

        detection_confidence=float(track.confidence),
        plate_confidence=float(ocr.plate_confidence),
        province_confidence=float(ocr.province_confidence),

        sharpness=float(track.sharpness),
        ocr_ms=float(ocr.processing_ms),

        validation_status=(
            recognition.status.value
            if recognition is not None else None
        ),

        consensus_status=(
            consensus.status
            if consensus is not None
            else ConsensusStatus.PENDING
        ),

        plate_candidate=plate_candidate,
        province_candidate=province_candidate,

        confirmed_plate=(
            consensus.plate
            if consensus is not None
            and consensus.is_confirmed
            else None
        ),

        confirmed_province=(
            consensus.province
            if consensus is not None
            and consensus.is_confirmed
            else None
        ),

        total_observations=(
            consensus.total_observations
            if consensus is not None else 0
        ),

        consensus_reason=(
            consensus.reason
            if consensus is not None else None
        ),

        crop_base64=crop_base64,
        crop_width=width,
        crop_height=height
    )


class OCRResultBuffer:

    def __init__(self, max_results: int = 20):

        if max_results < 1:
            raise ValueError("max_results must be positive")

        self._lock = Lock()
        self._max_results = max_results
        self._session_id: UUID | None = None
        self._active = False

        self._results: OrderedDict[int, LiveOCRResult] = (
            OrderedDict()
        )

    def begin_session(self, session_id: UUID):

        with self._lock:
            self._session_id = session_id
            self._active = True
            self._results.clear()

    def publish(
        self,
        session_id: UUID,
        result: LiveOCRResult
    ) -> bool:

        with self._lock:

            if not self._active:
                return False

            if session_id != self._session_id:
                return False

            previous = self._results.get(result.track_id)

            if (
                previous is not None
                and result.frame_number <= previous.frame_number
            ):
                return False

            self._results[result.track_id] = result

            self._results.move_to_end(result.track_id)

            while len(self._results) > self._max_results:
                self._results.popitem(last=False)

            return True

    def publish_frame(
        self,
        session_id: UUID,
        output: RunnerFrame
    ):

        for observation in output.recognition.observations:

            if not observation.ocr_executed:
                continue

            try:
                result = build_ocr_result(
                    observation,
                    output.frame_number
                )

                if result is not None:
                    self.publish(session_id, result)

            except (ValueError, TypeError, AttributeError):
                logger.exception(
                    "Unable to build live OCR result"
                )

    def get_latest(
        self,
        session_id: UUID
    ) -> OCRResultsSnapshot | None:

        with self._lock:

            if session_id != self._session_id:
                return None

            return OCRResultsSnapshot(
                session_id=session_id,
                results=tuple(
                    reversed(self._results.values())
                )
            )

    def end_session(self, session_id: UUID) -> bool:

        with self._lock:

            if session_id != self._session_id:
                return False

            self._active = False
            return True

    def clear(self):

        with self._lock:
            self._session_id = None
            self._active = False
            self._results.clear()
