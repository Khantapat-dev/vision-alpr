
from dataclasses import dataclass

from app.schemas.detection import PlateDetection


@dataclass
class TrackedPlate:

    track_id: int
    detection: PlateDetection

    @property
    def confidence(self) -> float:
        return self.detection.confidence

    @property
    def sharpness(self) -> float:
        return self.detection.sharpness

    @property
    def bbox(self):
        return self.detection.bbox

    @property
    def crop(self):
        return self.detection.crop


@dataclass
class TrackingResult:

    tracks: list[TrackedPlate]
    inference_ms: float
    processing_ms: float

    @property
    def total(self) -> int:
        return len(self.tracks)

    @property
    def track_ids(self) -> list[int]:
        return [
            track.track_id
            for track in self.tracks
        ]
