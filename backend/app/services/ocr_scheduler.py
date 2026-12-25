
from app.schemas.tracking import TrackedPlate

from app.schemas.scheduling import (
    OCRSchedulingConfig,
    TrackOCRState,
    SchedulingDecision,
    SchedulingReason
)

from app.core.recognition_validation import (
    RecognitionStatus
)


class OCRScheduler:

    def __init__(
        self,
        config: OCRSchedulingConfig | None = None
    ):

        self.config = config or OCRSchedulingConfig()

        self.states: dict[int, TrackOCRState] = {}

    def get_state(
        self,
        track_id: int
    ) -> TrackOCRState:

        if track_id not in self.states:

            self.states[track_id] = TrackOCRState(
                track_id=track_id
            )

        return self.states[track_id]

    def evaluate(
        self,
        track: TrackedPlate,
        frame_number: int
    ) -> SchedulingDecision:

        config = self.config

        state = self.get_state(track.track_id)

        reason = SchedulingReason.READY

        if state.attempts >= config.max_attempts:

            reason = SchedulingReason.MAX_ATTEMPTS

        elif track.confidence < config.min_confidence:

            reason = SchedulingReason.LOW_CONFIDENCE

        elif (
            track.detection.width < config.min_width
            or track.detection.height < config.min_height
        ):

            reason = SchedulingReason.SMALL_CROP

        elif track.sharpness < config.min_sharpness:

            reason = SchedulingReason.LOW_SHARPNESS

        elif (
            state.last_ocr_frame is not None
            and frame_number - state.last_ocr_frame
            < config.frame_interval
        ):

            reason = SchedulingReason.FRAME_INTERVAL

        return SchedulingDecision(
            track_id=track.track_id,
            should_recognize=(
                reason == SchedulingReason.READY
            ),
            reason=reason
        )

    def record_attempt(
        self,
        track_id: int,
        frame_number: int
    ):

        state = self.get_state(track_id)

        state.attempts += 1

        state.last_ocr_frame = frame_number

    def record_result(
        self,
        track_id: int,
        status: RecognitionStatus
    ):

        state = self.get_state(track_id)

        if status == RecognitionStatus.ACCEPTED:

            state.accepted += 1

        elif status == RecognitionStatus.RETRY:

            state.retry += 1

        elif status == RecognitionStatus.REJECTED:

            state.rejected += 1

    def reset(self):

        self.states.clear()
