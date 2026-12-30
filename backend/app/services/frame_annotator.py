
import cv2
import numpy as np

from app.schemas.consensus import ConsensusStatus

from app.schemas.tracking_recognition import (
    TrackedRecognition,
    TrackingRecognitionResult
)


class FrameAnnotator:

    COLORS = {
        ConsensusStatus.PENDING: (0, 255, 255),
        ConsensusStatus.PARTIAL: (0, 165, 255),
        ConsensusStatus.CONFIRMED: (0, 255, 0)
    }

    def _get_status(
        self,
        observation: TrackedRecognition
    ) -> ConsensusStatus:

        if observation.consensus is None:
            return ConsensusStatus.PENDING

        return observation.consensus.status

    def annotate(
        self,
        frame: np.ndarray,
        result: TrackingRecognitionResult
    ) -> np.ndarray:

        annotated = frame.copy()

        for observation in result.observations:

            bbox = observation.track.bbox

            status = self._get_status(observation)

            color = self.COLORS[status]

            # Draw license plate bounding box

            cv2.rectangle(
                annotated,
                (bbox.x1, bbox.y1),
                (bbox.x2, bbox.y2),
                color,
                2
            )

            # Create detection label

            label = (
                f"ID {observation.track_id} | "
                f"{observation.track.confidence:.1%} | "
                f"{status.value.upper()}"
            )

            self._draw_label(
                image=annotated,
                label=label,
                x=bbox.x1,
                y=bbox.y1,
                color=color
            )

        return annotated

    def _draw_label(
        self,
        image: np.ndarray,
        label: str,
        x: int,
        y: int,
        color: tuple[int, int, int]
    ) -> None:

        font = cv2.FONT_HERSHEY_SIMPLEX

        font_scale = 0.45

        thickness = 1

        (text_width, text_height), baseline = (
            cv2.getTextSize(
                label,
                font,
                font_scale,
                thickness
            )
        )

        image_height, image_width = image.shape[:2]

        padding = 4

        label_width = text_width + padding * 2

        label_height = (
            text_height + baseline + padding * 2
        )

        left = max(
            0,
            min(x, image_width - label_width)
        )

        top = max(
            0,
            min(
                y - label_height,
                image_height - label_height
            )
        )

        cv2.rectangle(
            image,
            (left, top),
            (
                left + label_width,
                top + label_height
            ),
            color,
            -1
        )

        cv2.putText(
            image,
            label,
            (
                left + padding,
                top + text_height + padding
            ),
            font,
            font_scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA
        )
