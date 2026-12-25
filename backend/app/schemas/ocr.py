
from dataclasses import dataclass


@dataclass(frozen=True)
class OCRTextRegion:

    text: str
    confidence: float

    polygon: list[list[float]]

    center_x: float
    center_y: float
    relative_y: float


@dataclass
class OCRResult:

    plate: str
    province: str

    plate_confidence: float
    province_confidence: float

    regions: list[OCRTextRegion]
    plate_regions: list[OCRTextRegion]
    province_regions: list[OCRTextRegion]
    ignored_regions: list[OCRTextRegion]

    inference_ms: float
    processing_ms: float

    @property
    def total_regions(self) -> int:
        return len(self.regions)

    @property
    def has_plate(self) -> bool:
        return bool(self.plate)

    @property
    def has_province(self) -> bool:
        return bool(self.province)
