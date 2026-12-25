
from datetime import datetime, timezone
from time import monotonic
from uuid import uuid4

from app.schemas.consensus import ConsensusResult

from app.schemas.recognition_event import (
    CameraConfig,
    RecognitionEvent
)


class RecognitionEventService:

    def __init__(
        self,
        camera: CameraConfig,
        cooldown_seconds: float = 30.0
    ):

        if cooldown_seconds < 0:
            raise ValueError("Invalid cooldown")

        self.camera = camera

        self.cooldown_seconds = cooldown_seconds

        self.emitted_tracks: set[int] = set()

        self.recent_plates: dict[str, float] = {}


    def _cleanup(self, now: float) -> None:

        expired_keys = [
            key
            for key, timestamp in self.recent_plates.items()
            if now - timestamp >= self.cooldown_seconds
        ]

        for key in expired_keys:
            self.recent_plates.pop(key, None)


    def process(
        self,
        consensus: ConsensusResult,
        frame_number: int
    ) -> RecognitionEvent | None:

        if not consensus.is_confirmed:
            return None

        if consensus.track_id in self.emitted_tracks:
            return None

        plate = consensus.plate
        province = consensus.province
        plate_key = consensus.plate_key

        if not plate or not province or not plate_key:
            return None

        if (
            consensus.plate_candidate is None
            or consensus.province_candidate is None
        ):
            return None

        now = monotonic()

        self._cleanup(now)

        # Prevent duplicate plate recognition

        if plate_key in self.recent_plates:

            self.emitted_tracks.add(
                consensus.track_id
            )

            return None

        event = RecognitionEvent(
            event_id=str(uuid4()),
            camera_id=self.camera.camera_id,
            location=self.camera.location,
            direction=self.camera.direction,
            track_id=consensus.track_id,
            frame_number=frame_number,
            plate=plate,
            province=province,
            plate_key=plate_key,
            plate_votes=consensus.plate_candidate.votes,
            province_votes=consensus.province_candidate.votes,
            detected_at=datetime.now(timezone.utc)
        )

        self.emitted_tracks.add(
            consensus.track_id
        )

        self.recent_plates[plate_key] = now

        return event


    def reset(self) -> None:

        self.emitted_tracks.clear()

        self.recent_plates.clear()
