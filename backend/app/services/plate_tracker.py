
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from ultralytics import YOLO

from app.schemas.detection import (
    BoundingBox,
    PlateDetection
)

from app.schemas.tracking import (
    TrackedPlate,
    TrackingResult
)


class PlateTrackingService:

    def __init__(
        self,
        model_path: str | Path,
        device: str | None = None,
        confidence: float = 0.10,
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

        if not 0 < confidence <= 1:
            raise ValueError("Invalid confidence")

        if not 0 <= padding <= 0.5:
            raise ValueError("Invalid padding")

        if image_size <= 0:
            raise ValueError("Invalid image size")

        if min_width <= 0 or min_height <= 0:
            raise ValueError("Invalid minimum size")

        if not 0 < min_aspect_ratio <= max_aspect_ratio:
            raise ValueError("Invalid aspect ratio")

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

    def _create_detection(
        self,
        image: np.ndarray,
        coordinates,
        confidence: float
    ) -> PlateDetection | None:

        image_height, image_width = image.shape[:2]

        x1, y1, x2, y2 = [
            int(round(float(value)))
            for value in coordinates
        ]

        # Clamp bounding box to image boundaries

        x1 = max(0, min(x1, image_width))
        x2 = max(0, min(x2, image_width))

        y1 = max(0, min(y1, image_height))
        y2 = max(0, min(y2, image_height))

        bbox = BoundingBox(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2
        )

        # Validate dimensions

        if bbox.width < self.min_width:
            return None

        if bbox.height < self.min_height:
            return None

        if not (
            self.min_aspect_ratio
            <= bbox.aspect_ratio
            <= self.max_aspect_ratio
        ):
            return None

        # Calculate padding

        padding_x = round(
            bbox.width * self.padding
        )

        padding_y = round(
            bbox.height * self.padding
        )

        padded_bbox = BoundingBox(
            x1=max(0, x1 - padding_x),
            y1=max(0, y1 - padding_y),
            x2=min(image_width, x2 + padding_x),
            y2=min(image_height, y2 + padding_y)
        )

        crop = image[
            padded_bbox.y1:padded_bbox.y2,
            padded_bbox.x1:padded_bbox.x2
        ].copy()

        if crop.size == 0:
            return None

        # Calculate image sharpness

        gray = cv2.cvtColor(
            crop,
            cv2.COLOR_BGR2GRAY
        )

        sharpness = float(
            cv2.Laplacian(
                gray,
                cv2.CV_64F
            ).var()
        )

        return PlateDetection(
            bbox=bbox,
            padded_bbox=padded_bbox,
            confidence=confidence,
            sharpness=sharpness,
            crop=crop
        )

    def track(
        self,
        image: np.ndarray
    ) -> TrackingResult:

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

        self._synchronize()

        inference_start = perf_counter()

        results = self.model.track(
            source=image,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.confidence,
            imgsz=self.image_size,
            device=self.device,
            verbose=False
        )

        self._synchronize()

        inference_ms = (
            perf_counter() - inference_start
        ) * 1000

        tracks = []

        for result in results:

            boxes = result.boxes

            if boxes is None or boxes.id is None:
                continue

            coordinates = boxes.xyxy.cpu().numpy()

            track_ids = (
                boxes.id.int().cpu().tolist()
            )

            confidences = boxes.conf.cpu().tolist()

            for bbox, track_id, confidence in zip(
                coordinates,
                track_ids,
                confidences
            ):

                detection = self._create_detection(
                    image=image,
                    coordinates=bbox,
                    confidence=confidence
                )

                if detection is None:
                    continue

                tracks.append(
                    TrackedPlate(
                        track_id=track_id,
                        detection=detection
                    )
                )

        tracks.sort(
            key=lambda item: item.track_id
        )

        processing_ms = (
            perf_counter() - processing_start
        ) * 1000

        return TrackingResult(
            tracks=tracks,
            inference_ms=inference_ms,
            processing_ms=processing_ms
        )
