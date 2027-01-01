
import cv2
import numpy as np

from app.schemas.consensus import ConsensusStatus

from app.schemas.overlay import OverlayOptions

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

    def __init__(
        self,
        options: OverlayOptions | None = None
    ):

        self.options = (
            options
            if options is not None
            else OverlayOptions()
        )

    # --------------------------------------------------
    # Consensus Status
    # --------------------------------------------------

    def _get_status(
        self,
        observation: TrackedRecognition
    ) -> ConsensusStatus:

        if observation.consensus is None:
            return ConsensusStatus.PENDING

        return observation.consensus.status

    # --------------------------------------------------
    # Detection Label
    # --------------------------------------------------

    def _build_label(
        self,
        observation: TrackedRecognition,
        status: ConsensusStatus,
        options: OverlayOptions
    ) -> str:

        parts = []

        if options.show_track_id:

            parts.append(
                f"ID {observation.track_id}"
            )

        if options.show_confidence:

            parts.append(
                f"{observation.track.confidence:.1%}"
            )

        if options.show_status:

            parts.append(
                status.value.upper()
            )

        return " | ".join(parts)

    # --------------------------------------------------
    # Frame Annotation
    # --------------------------------------------------

    def annotate(
        self,
        frame: np.ndarray,
        result: TrackingRecognitionResult,
        options: OverlayOptions | None = None
    ) -> np.ndarray:

        active_options = (
            options
            if options is not None
            else self.options
        )

        # Preserve the original frame.

        annotated = frame.copy()

        # Skip drawing when the overlay is disabled.

        if not active_options.has_visible_elements:

            return annotated

        image_height, image_width = (
            annotated.shape[:2]
        )

        if image_height == 0 or image_width == 0:

            return annotated

        for observation in result.observations:

            bbox = observation.track.bbox

            status = self._get_status(
                observation
            )

            color = self.COLORS[status]

            # Skip invalid or fully out-of-frame boxes.

            if (
                bbox.x2 <= bbox.x1
                or bbox.y2 <= bbox.y1
                or bbox.x2 < 0
                or bbox.y2 < 0
                or bbox.x1 >= image_width
                or bbox.y1 >= image_height
            ):

                continue

            # Clamp coordinates to image boundaries.

            x1 = max(
                0,
                min(bbox.x1, image_width - 1)
            )

            y1 = max(
                0,
                min(bbox.y1, image_height - 1)
            )

            x2 = max(
                0,
                min(bbox.x2, image_width - 1)
            )

            y2 = max(
                0,
                min(bbox.y2, image_height - 1)
            )

            if x2 <= x1 or y2 <= y1:

                continue

            # Draw bounding box.

            if active_options.show_bounding_box:

                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

            # Build label using enabled options.

            label = self._build_label(
                observation=observation,
                status=status,
                options=active_options
            )

            # Draw label only when it contains text.

            if label:

                self._draw_label(
                    image=annotated,
                    label=label,
                    x=x1,
                    y=y1,
                    color=color
                )

        return annotated

    # --------------------------------------------------
    # Label Rendering
    # --------------------------------------------------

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

        padding = 4

        image_height, image_width = (
            image.shape[:2]
        )

        # Calculate label dimensions.

        (text_width, text_height), baseline = (
            cv2.getTextSize(
                label,
                font,
                font_scale,
                thickness
            )
        )

        label_width = (
            text_width + padding * 2
        )

        label_height = (
            text_height
            + baseline
            + padding * 2
        )

        # Reduce font size for narrow frames.

        while (
            label_width > image_width
            or label_height > image_height
        ) and font_scale > 0.2:

            font_scale = max(
                0.2,
                font_scale - 0.05
            )

            (text_width, text_height), baseline = (
                cv2.getTextSize(
                    label,
                    font,
                    font_scale,
                    thickness
                )
            )

            label_width = (
                text_width + padding * 2
            )

            label_height = (
                text_height
                + baseline
                + padding * 2
            )

        # Skip labels that cannot fit.

        if (
            label_width > image_width
            or label_height > image_height
        ):

            return

        # Keep label inside horizontal boundaries.

        left = max(
            0,
            min(x, image_width - label_width)
        )

        # Prefer positioning above the bounding box.

        if y >= label_height:

            top = y - label_height

        else:

            top = y

        # Keep label inside vertical boundaries.

        top = max(
            0,
            min(top, image_height - label_height)
        )

        # Draw label background.

        cv2.rectangle(
            image,
            (left, top),
            (
                left + label_width - 1,
                top + label_height - 1
            ),
            color,
            -1
        )

        # Draw label text.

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
