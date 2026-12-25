
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BoundingBox:

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def aspect_ratio(self) -> float:

        if self.height <= 0:
            return 0.0

        return self.width / self.height


@dataclass
class PlateDetection:

    bbox: BoundingBox
    padded_bbox: BoundingBox

    confidence: float
    sharpness: float

    crop: np.ndarray

    @property
    def width(self) -> int:
        return self.crop.shape[1]

    @property
    def height(self) -> int:
        return self.crop.shape[0]


@dataclass
class DetectionResult:

    detections: list[PlateDetection]

    inference_ms: float
    processing_ms: float

    @property
    def total(self) -> int:
        return len(self.detections)
