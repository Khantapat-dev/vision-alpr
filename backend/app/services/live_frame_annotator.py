
import numpy as np

from app.schemas.tracking_recognition import (
    TrackingRecognitionResult
)

from app.schemas.overlay import OverlayOptions

from app.services.frame_annotator import FrameAnnotator

from app.services.overlay_store import OverlayStore


class LiveFrameAnnotator(FrameAnnotator):

    def __init__(
        self,
        overlay_store: OverlayStore
    ):

        super().__init__()

        self._overlay_store = overlay_store

    def annotate(
        self,
        frame: np.ndarray,
        result: TrackingRecognitionResult,
        options: OverlayOptions | None = None
    ) -> np.ndarray:

        active_options = (
            options
            if options is not None
            else self._overlay_store.get()
        )

        return super().annotate(
            frame=frame,
            result=result,
            options=active_options
        )
