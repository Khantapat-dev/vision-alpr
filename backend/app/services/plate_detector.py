
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from ultralytics import YOLO

from app.schemas.detection import (
    BoundingBox,
    PlateDetection,
    DetectionResult
)


class LicensePlateDetector:

    def __init__(
        self,
        model_path: str | Path,
        device: str | None = None,
        confidence: float = 0.65,
        image_size: int = 640,
        padding: float = 0.05,
        min_width: int = 40,
        min_height: int = 15,
        min_aspect_ratio: float = 1.0,
        max_aspect_ratio: float = 6.0
    ):

        model_path = Path(model_path)

        if not model_path.is_file():
            raise FileNotFoundError(model_path)

        self.device = device or (
            "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )

        self.confidence = confidence
        self.image_size = image_size
        self.padding = padding

        self.min_width = min_width
        self.min_height = min_height

        self.min_aspect_ratio = min_aspect_ratio
        self.max_aspect_ratio = max_aspect_ratio

        self.model = YOLO(str(model_path))

    def _synchronize(self):

        if self.device == "mps":
            torch.mps.synchronize()

    def _is_valid_bbox(
        self,
        bbox: BoundingBox
    ) -> bool:

        return (
            bbox.width >= self.min_width
            and bbox.height >= self.min_height
            and self.min_aspect_ratio
            <= bbox.aspect_ratio
            <= self.max_aspect_ratio
        )

    def _clamp_bbox(
        self,
        bbox: BoundingBox,
        image_width: int,
        image_height: int
    ) -> BoundingBox:

        return BoundingBox(
            x1=max(0, min(bbox.x1, image_width)),
            y1=max(0, min(bbox.y1, image_height)),
            x2=max(0, min(bbox.x2, image_width)),
            y2=max(0, min(bbox.y2, image_height))
        )

    def _add_padding(
        self,
        bbox: BoundingBox,
        image_width: int,
        image_height: int
    ) -> BoundingBox:

        padding_x = round(
            bbox.width * self.padding
        )

        padding_y = round(
            bbox.height * self.padding
        )

        padded = BoundingBox(
            x1=bbox.x1 - padding_x,
            y1=bbox.y1 - padding_y,
            x2=bbox.x2 + padding_x,
            y2=bbox.y2 + padding_y
        )

        return self._clamp_bbox(
            padded,
            image_width,
            image_height
        )

    def _calculate_sharpness(
        self,
        image: np.ndarray
    ) -> float:

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        return float(
            cv2.Laplacian(
                gray,
                cv2.CV_64F
            ).var()
        )

    def detect(
        self,
        image: np.ndarray
    ) -> DetectionResult:

        if (
            not isinstance(image, np.ndarray)
            or image.size == 0
            or image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
        ):
            raise ValueError(
                "Expected a non-empty uint8 BGR image"
            )

        processing_start = perf_counter()

        image_height, image_width = image.shape[:2]

        self._synchronize()

        inference_start = perf_counter()

        results = self.model.predict(
            source=image,
            device=self.device,
            conf=self.confidence,
            imgsz=self.image_size,
            verbose=False
        )

        self._synchronize()

        inference_ms = (
            perf_counter() - inference_start
        ) * 1000

        detections = []

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                confidence = float(
                    box.conf.item()
                )

                x1, y1, x2, y2 = (
                    box.xyxy[0].cpu().tolist()
                )

                bbox = BoundingBox(
                    x1=round(x1),
                    y1=round(y1),
                    x2=round(x2),
                    y2=round(y2)
                )

                bbox = self._clamp_bbox(
                    bbox,
                    image_width,
                    image_height
                )

                if not self._is_valid_bbox(bbox):
                    continue

                padded_bbox = self._add_padding(
                    bbox,
                    image_width,
                    image_height
                )

                crop = image[
                    padded_bbox.y1:padded_bbox.y2,
                    padded_bbox.x1:padded_bbox.x2
                ].copy()

                if crop.size == 0:
                    continue

                sharpness = (
                    self._calculate_sharpness(crop)
                )

                detections.append(
                    PlateDetection(
                        bbox=bbox,
                        padded_bbox=padded_bbox,
                        confidence=confidence,
                        sharpness=sharpness,
                        crop=crop
                    )
                )

        detections.sort(
            key=lambda item: item.confidence,
            reverse=True
        )

        processing_ms = (
            perf_counter() - processing_start
        ) * 1000

        return DetectionResult(
            detections=detections,
            inference_ms=inference_ms,
            processing_ms=processing_ms
        )
