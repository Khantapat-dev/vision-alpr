
import logging

from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock, Thread
from time import perf_counter
from uuid import UUID, uuid4

import httpx

from app.core.config import settings

from app.pipelines.recognition_factory import (
    create_recognition_pipeline
)

from app.schemas.recognition_control import (
    RecognitionStatus,
    RecognitionStartRequest,
    RecognitionStatusResponse,
    RecognitionControlResponse,
    RecognitionMetrics
)

from app.schemas.recognition_runner import (
    RunnerStatus,
    RunnerFrame
)

from app.schemas.recognition_event import (
    CameraConfig
)

from app.schemas.streaming import (
    FrameBufferSnapshot
)

from app.services.recognition_runner import (
    RecognitionRunner
)

from app.services.recognition_source import (
    resolve_recognition_source
)

from app.services.recognition_event_service import (
    RecognitionEventService
)

from app.services.recognition_api_client import (
    RecognitionAPIClient
)

from app.services.frame_buffer import (
    FrameBuffer
)

from app.services.jpeg_encoder import (
    JPEGEncoder,
    JPEGEncodingError
)


from app.schemas.overlay import OverlayOptions
from app.schemas.detection_metadata import DetectionSnapshot

from app.services.detection_buffer import DetectionBuffer
from app.services.detection_snapshot import build_detection_snapshot
from app.services.overlay_store import OverlayStore
from app.services.live_frame_annotator import LiveFrameAnnotator


from app.schemas.ocr_result import OCRResultsSnapshot
from app.services.ocr_result_buffer import OCRResultBuffer


logger = logging.getLogger(__name__)


ACTIVE_STATUSES = {
    RecognitionStatus.STARTING,
    RecognitionStatus.RUNNING,
    RecognitionStatus.STOPPING
}


class RecognitionManagerError(RuntimeError):

    pass


class RecognitionManager:

    def __init__(self):

        self._lock = Lock()

        self._stop_event = Event()

        self._thread: Thread | None = None

        self._runner: RecognitionRunner | None = None

        self._session = RecognitionStatusResponse()

        self._confirmed_tracks: set[int] = set()

        self._processing_started: float | None = None

        self._shutdown = False

        # Live Streaming

        self._frame_buffer = FrameBuffer()

        self._jpeg_encoder = JPEGEncoder()

        self._detection_buffer = DetectionBuffer()

        self._overlay_store = OverlayStore()

        self._ocr_result_buffer = OCRResultBuffer()

    # --------------------------------------------------
    # Public Methods
    # --------------------------------------------------

    def get_status(self) -> RecognitionStatusResponse:

        with self._lock:

            return self._session.model_copy(
                deep=True
            )

    def get_stream_snapshot(
        self
    ) -> FrameBufferSnapshot:

        return self._frame_buffer.get_snapshot()

    def get_detection_snapshot(
        self,
        session_id: UUID | None = None
    ) -> DetectionSnapshot | None:

        return self._detection_buffer.get_latest(
            session_id
        )

    def get_ocr_results(
        self,
        session_id: UUID
    ) -> OCRResultsSnapshot | None:

        return self._ocr_result_buffer.get_latest(session_id)

    def get_overlay_options(self) -> OverlayOptions:

        return self._overlay_store.get()

    def update_overlay_options(
        self,
        options: OverlayOptions
    ) -> OverlayOptions:

        return self._overlay_store.update(options)

    def reset_overlay_options(self) -> OverlayOptions:

        return self._overlay_store.reset()

    def start(
        self,
        request: RecognitionStartRequest
    ) -> RecognitionControlResponse:

        source_path = resolve_recognition_source(
            request
        )

        request = request.model_copy(deep=True)

        with self._lock:

            if self._shutdown:

                raise RecognitionManagerError(
                    "Recognition manager is shutting down"
                )

            if (
                self._session.status in ACTIVE_STATUSES
                or (
                    self._thread is not None
                    and self._thread.is_alive()
                )
            ):

                raise RecognitionManagerError(
                    "A recognition session is already active"
                )

            # Reset session state

            self._stop_event = Event()

            self._runner = None

            self._confirmed_tracks = set()

            self._processing_started = None

            session_id = uuid4()

            self._session = RecognitionStatusResponse(
                session_id=session_id,
                status=RecognitionStatus.STARTING,
                source_type=request.source_type,
                source=request.source,
                direction=request.direction,
                frame_interval=request.frame_interval,
                publish=request.publish,
                started_at=datetime.now(timezone.utc),
                metrics=RecognitionMetrics()
            )

            # Initialize streaming session

            self._jpeg_encoder.reset()

            self._frame_buffer.begin_session(
                session_id
            )

            self._detection_buffer.begin_session(
                session_id
            )

            self._ocr_result_buffer.begin_session(session_id)

            self._thread = Thread(
                target=self._run_worker,
                args=(
                    request,
                    source_path,
                    session_id
                ),
                name="vision-recognition-worker",
                daemon=True
            )

            try:

                self._thread.start()

            except Exception as exc:

                self._session.status = (
                    RecognitionStatus.FAILED
                )

                self._session.error = str(exc)

                self._session.finished_at = (
                    datetime.now(timezone.utc)
                )

                self._frame_buffer.end_session(
                    session_id
                )

                self._detection_buffer.end_session(
                    session_id
                )

                self._ocr_result_buffer.end_session(session_id)

                raise RecognitionManagerError(
                    "Unable to start recognition worker"
                ) from exc

            return RecognitionControlResponse(
                message="Recognition session started",
                session=self._session.model_copy(
                    deep=True
                )
            )

    def stop(self) -> RecognitionControlResponse:

        with self._lock:

            if self._session.status not in ACTIVE_STATUSES:

                return RecognitionControlResponse(
                    message="No active recognition session",
                    session=self._session.model_copy(
                        deep=True
                    )
                )

            self._request_stop_locked()

            return RecognitionControlResponse(
                message="Recognition stop requested",
                session=self._session.model_copy(
                    deep=True
                )
            )

    def shutdown(
        self,
        timeout: float = 15.0
    ) -> bool:

        with self._lock:

            self._shutdown = True

            if self._session.status in ACTIVE_STATUSES:

                self._request_stop_locked()

            thread = self._thread

        # Never hold the manager lock while joining.

        if thread is not None and thread.is_alive():

            thread.join(timeout=timeout)

            if thread.is_alive():

                logger.warning(
                    "Recognition worker shutdown timed out"
                )

                return False

        self._frame_buffer.clear()

        self._detection_buffer.clear()

        self._ocr_result_buffer.clear()

        return True

    # --------------------------------------------------
    # Internal Lifecycle
    # --------------------------------------------------

    def _request_stop_locked(self) -> None:

        self._stop_event.set()

        self._session.status = (
            RecognitionStatus.STOPPING
        )

        if self._runner is not None:

            self._runner.stop()

    def _run_worker(
        self,
        request: RecognitionStartRequest,
        source_path: Path | int,
        session_id: UUID
    ) -> None:

        runner = None

        api_client = None

        error = None

        final_status = RecognitionStatus.COMPLETED

        try:

            # 1. Check cancellation before initialization

            if self._stop_event.is_set():

                final_status = RecognitionStatus.STOPPED

                return

            # 2. Initialize a fresh AI pipeline

            pipeline = create_recognition_pipeline(
                frame_interval=request.frame_interval
            )

            if self._stop_event.is_set():

                final_status = RecognitionStatus.STOPPED

                return

            # 3. Initialize recognition runner

            runner = RecognitionRunner(
                pipeline=pipeline,
                annotator=LiveFrameAnnotator(
                    overlay_store=self._overlay_store
                )
            )

            # 4. Initialize recognition event service

            event_service = RecognitionEventService(
                camera=CameraConfig(
                    camera_id=(
                        f"camera-{request.direction.value}-01"
                    ),
                    location=settings.recognition_location,
                    direction=request.direction
                ),
                cooldown_seconds=(
                    settings.recognition_cooldown_seconds
                )
            )

            # 5. Initialize API client when publishing

            if request.publish:

                api_client = RecognitionAPIClient(
                    base_url=settings.recognition_api_url,
                    timeout=settings.recognition_api_timeout
                )

            # 6. Register runner and update session

            with self._lock:

                self._runner = runner

                if self._stop_event.is_set():

                    runner.stop()

                    final_status = RecognitionStatus.STOPPED

                    return

                self._session.status = (
                    RecognitionStatus.RUNNING
                )

                self._processing_started = perf_counter()

            # 7. Process video in background

            def on_frame(output: RunnerFrame):

                self._on_frame(
                    output=output,
                    runner=runner,
                    event_service=event_service,
                    api_client=api_client,
                    session_id=session_id
                )

            runner.run(
                source=source_path,
                on_frame=on_frame
            )

            # 8. Map runner status to manager status

            if runner.status == RunnerStatus.STOPPED:

                final_status = RecognitionStatus.STOPPED

            elif runner.status == RunnerStatus.FAILED:

                final_status = RecognitionStatus.FAILED

                error = runner.error

            else:

                final_status = RecognitionStatus.COMPLETED

        except Exception as exc:

            logger.exception(
                "Recognition worker failed"
            )

            final_status = RecognitionStatus.FAILED

            error = str(exc)

        finally:

            # 9. Release API client

            if api_client is not None:

                try:

                    api_client.close()

                except Exception as exc:

                    logger.exception(
                        "Unable to close recognition API client"
                    )

                    final_status = RecognitionStatus.FAILED

                    error = error or str(exc)

            # 10. Finalize session

            with self._lock:

                if runner is not None:

                    metrics = self._session.metrics

                    metrics.processed_frames = (
                        runner.processed_frames
                    )

                    metrics.source_fps = (
                        runner.source_fps
                    )

                    metrics.actual_fps = (
                        runner.actual_fps
                    )

                    metrics.elapsed_seconds = (
                        runner.elapsed_seconds
                    )

                    metrics.tracked_plates = 0

                if (
                    final_status != RecognitionStatus.FAILED
                    and self._stop_event.is_set()
                ):

                    final_status = RecognitionStatus.STOPPED

                self._session.status = final_status

                self._session.error = error

                self._session.finished_at = (
                    datetime.now(timezone.utc)
                )

                self._runner = None

                # End streaming session while retaining
                # the latest successfully encoded frame.

                self._frame_buffer.end_session(
                    session_id
                )

                self._detection_buffer.end_session(
                    session_id
                )

                self._ocr_result_buffer.end_session(session_id)

    # --------------------------------------------------
    # Frame Processing
    # --------------------------------------------------

    def _on_frame(
        self,
        output: RunnerFrame,
        runner: RecognitionRunner,
        event_service: RecognitionEventService,
        api_client: RecognitionAPIClient | None,
        session_id: UUID
    ) -> None:

        result = output.recognition

        # 1. Update recognition metrics

        with self._lock:

            metrics = self._session.metrics

            metrics.processed_frames = (
                runner.processed_frames
            )

            metrics.source_fps = (
                runner.source_fps
            )

            metrics.actual_fps = output.fps

            metrics.processing_ms = (
                output.processing_ms
            )

            metrics.tracked_plates = result.total

            if self._processing_started is not None:

                metrics.elapsed_seconds = (
                    perf_counter()
                    - self._processing_started
                )

            for observation in result.confirmed:

                self._confirmed_tracks.add(
                    observation.track_id
                )

            metrics.confirmed_tracks = len(
                self._confirmed_tracks
            )

        # 2. Stop processing new events if cancelled

        if self._stop_event.is_set():

            return

        # Capture OCR independently of the MJPEG FPS limiter.

        self._ocr_result_buffer.publish_frame(
            session_id=session_id,
            output=output
        )

        # 3. Publish annotated frame for live streaming

        self._publish_stream_frame(
            output=output,
            session_id=session_id
        )

        # 4. Generate recognition events

        for observation in result.confirmed:

            if self._stop_event.is_set():

                break

            if observation.consensus is None:

                continue

            event = event_service.process(
                consensus=observation.consensus,
                frame_number=result.frame_number
            )

            if event is None:

                continue

            with self._lock:

                self._session.metrics.total_events += 1

            # 5. Publish recognition event

            if api_client is None:

                continue

            try:

                response = api_client.publish(
                    event
                )

                with self._lock:

                    self._session.metrics.published_events += 1

                logger.info(
                    "Recognition event published: %s",
                    response.get("action")
                )

            except httpx.HTTPError:

                with self._lock:

                    self._session.metrics.failed_events += 1

                logger.exception(
                    "Recognition event publishing failed"
                )

    # --------------------------------------------------
    # Live Streaming
    # --------------------------------------------------

    def _publish_stream_frame(
        self,
        output: RunnerFrame,
        session_id: UUID
    ) -> None:

        if self._stop_event.is_set():

            return

        try:

            encoded = self._jpeg_encoder.encode(
                output.annotated_frame
            )

            # Frame skipped by FPS limiter.

            if encoded is None:

                return

            # Cancellation may occur during encoding.

            if self._stop_event.is_set():

                return

            try:

                detection_snapshot = build_detection_snapshot(
                    session_id=session_id,
                    output=output
                )

            except (ValueError, TypeError, AttributeError):

                logger.exception(
                    "Unable to build detection snapshot for frame %s",
                    output.frame_number
                )

                return

            if self._stop_event.is_set():

                return

            published = self._frame_buffer.publish(
                session_id=session_id,
                frame_number=output.frame_number,
                jpeg_bytes=encoded.jpeg_bytes,
                width=encoded.width,
                height=encoded.height
            )

            if published:

                self._detection_buffer.publish(
                    detection_snapshot
                )

        except JPEGEncodingError:

            # Streaming failures must not interrupt
            # recognition event processing.

            logger.exception(
                "Unable to encode streaming frame %s",
                output.frame_number
            )
