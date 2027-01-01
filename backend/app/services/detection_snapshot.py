
from uuid import UUID

from app.schemas.consensus import ConsensusStatus

from app.schemas.detection_metadata import (
    DetectionBoundingBox,
    DetectionMetadata,
    DetectionSnapshot
)

from app.schemas.recognition_runner import RunnerFrame


def build_detection_snapshot(
    session_id: UUID,
    output: RunnerFrame
) -> DetectionSnapshot:

    height, width = output.frame.shape[:2]

    detections: list[DetectionMetadata] = []

    seen_track_ids: set[int] = set()

    for observation in output.recognition.observations:

        track = observation.track

        track_id = observation.track_id

        if track_id in seen_track_ids:

            continue

        bbox = track.bbox

        # Clamp coordinates to the original frame.

        x1 = max(0, min(int(bbox.x1), width))

        y1 = max(0, min(int(bbox.y1), height))

        x2 = max(0, min(int(bbox.x2), width))

        y2 = max(0, min(int(bbox.y2), height))

        # Ignore invalid bounding boxes.

        if x2 <= x1 or y2 <= y1:

            continue

        # Resolve consensus status.

        status = (
            observation.consensus.status
            if observation.consensus is not None
            else ConsensusStatus.PENDING
        )

        detection = DetectionMetadata(
            track_id=track_id,

            bbox=DetectionBoundingBox(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2
            ),

            confidence=float(track.confidence),

            sharpness=float(track.sharpness),

            status=status,

            ocr_executed=observation.ocr_executed
        )

        detections.append(detection)

        seen_track_ids.add(track_id)

    return DetectionSnapshot(
        session_id=session_id,

        frame_number=output.frame_number,

        width=width,

        height=height,

        detections=tuple(detections)
    )
