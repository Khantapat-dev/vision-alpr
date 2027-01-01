
from math import isfinite
from time import perf_counter
from typing import Callable

import cv2
import numpy as np

from app.core.config import settings

from app.schemas.streaming import EncodedFrame


class JPEGEncodingError(RuntimeError):

    pass


class JPEGEncoder:

    def __init__(
        self,
        max_fps: int = settings.streaming_max_fps,
        quality: int = settings.streaming_jpeg_quality,
        max_width: int = settings.streaming_max_width,
        clock: Callable[[], float] = perf_counter
    ):

        if not isfinite(max_fps) or max_fps <= 0:

            raise ValueError(
                "Maximum FPS must be positive and finite"
            )

        if not 1 <= quality <= 100:

            raise ValueError(
                "JPEG quality must be between 1 and 100"
            )

        if max_width <= 0:

            raise ValueError(
                "Maximum width must be positive"
            )

        self.max_fps = max_fps

        self.quality = quality

        self.max_width = max_width

        self.frame_interval = 1.0 / max_fps

        self._clock = clock

        self._last_encoded_at: float | None = None

    # --------------------------------------------------
    # Lifecycle
    # --------------------------------------------------

    def reset(self) -> None:

        self._last_encoded_at = None

    # --------------------------------------------------
    # FPS Limiting
    # --------------------------------------------------

    def should_encode(self) -> bool:

        if self._last_encoded_at is None:

            return True

        elapsed = (
            self._clock()
            - self._last_encoded_at
        )

        return elapsed >= self.frame_interval

    # --------------------------------------------------
    # Frame Validation
    # --------------------------------------------------

    def _validate_frame(
        self,
        frame: np.ndarray
    ) -> None:

        if not isinstance(frame, np.ndarray):

            raise JPEGEncodingError(
                "Frame must be a NumPy array"
            )

        if frame.size == 0:

            raise JPEGEncodingError(
                "Frame must not be empty"
            )

        if frame.dtype != np.uint8:

            raise JPEGEncodingError(
                "Frame must use uint8 data type"
            )

        if (
            frame.ndim != 3
            or frame.shape[2] != 3
        ):

            raise JPEGEncodingError(
                "Frame must be a three-channel BGR image"
            )

    # --------------------------------------------------
    # Frame Resizing
    # --------------------------------------------------

    def _resize_frame(
        self,
        frame: np.ndarray
    ) -> np.ndarray:

        height, width = frame.shape[:2]

        if width <= self.max_width:

            return frame

        scale = self.max_width / width

        new_width = self.max_width

        new_height = max(
            1,
            round(height * scale)
        )

        return cv2.resize(
            frame,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

    # --------------------------------------------------
    # JPEG Encoding
    # --------------------------------------------------

    def encode(
        self,
        frame: np.ndarray,
        force: bool = False
    ) -> EncodedFrame | None:

        # 1. Skip frames when FPS limit is reached.

        if not force and not self.should_encode():

            return None

        # 2. Validate the input image.

        self._validate_frame(frame)

        try:

            # 3. Resize without changing the
            #    original recognition frame.

            resized_frame = self._resize_frame(
                frame
            )

            height, width = resized_frame.shape[:2]

            # 4. Encode the image as JPEG.

            success, encoded = cv2.imencode(
                ".jpg",
                resized_frame,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    self.quality
                ]
            )

            if (
                not success
                or encoded is None
                or encoded.size == 0
            ):

                raise JPEGEncodingError(
                    "Unable to encode frame as JPEG"
                )

            # 5. Create an immutable byte sequence.

            jpeg_bytes = encoded.tobytes()

        except cv2.error as exc:

            raise JPEGEncodingError(
                f"OpenCV JPEG encoding failed: {exc}"
            ) from exc

        # 6. Update timestamp only after
        #    successful encoding.

        self._last_encoded_at = self._clock()

        return EncodedFrame(
            jpeg_bytes=jpeg_bytes,
            width=width,
            height=height
        )
