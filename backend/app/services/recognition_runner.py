
from pathlib import Path
from sys import platform
from time import perf_counter
from threading import Event, Lock
from collections.abc import Callable

import cv2

from app.pipelines.tracking_recognition_pipeline import (
    TrackingRecognitionPipeline
)

from app.services.frame_annotator import (
    FrameAnnotator
)

from app.schemas.recognition_runner import (
    RunnerStatus,
    RunnerFrame
)


class RecognitionRunner:

    def __init__(
        self,
        pipeline: TrackingRecognitionPipeline,
        annotator: FrameAnnotator | None = None
    ):

        self.pipeline = pipeline

        self.annotator = (
            annotator or FrameAnnotator()
        )

        self.status = RunnerStatus.IDLE

        self.processed_frames = 0

        self.source_fps = 0.0

        self.actual_fps = 0.0

        self.elapsed_seconds = 0.0

        self.error: str | None = None

        self._stop_event = Event()

        self._state_lock = Lock()

        self._has_started = False

    def stop(self) -> None:

        with self._state_lock:

            if self.status in (
                RunnerStatus.IDLE,
                RunnerStatus.RUNNING
            ):

                self._stop_event.set()

                self.status = RunnerStatus.STOPPING

    def run(
        self,
        source: str | Path | int,
        on_frame: Callable[[RunnerFrame], None] | None = None
    ) -> None:

        # 1. Protect runner initialization

        with self._state_lock:

            if self._has_started:

                raise RuntimeError(
                    "Runner has already been used"
                )

            self._has_started = True

            if self._stop_event.is_set():

                self.status = RunnerStatus.STOPPED

                return

            self.status = RunnerStatus.RUNNING

        cap = None

        run_start = perf_counter()

        final_status = RunnerStatus.COMPLETED

        try:

            video_source = (
                str(source)
                if isinstance(source, Path)
                else source
            )

            is_webcam = isinstance(video_source, int)

            if is_webcam and platform == "darwin":

                cap = cv2.VideoCapture(
                    video_source,
                    cv2.CAP_AVFOUNDATION
                )

            else:

                cap = cv2.VideoCapture(video_source)

            if not cap.isOpened():

                raise RuntimeError(
                    f"Unable to open source: {source}"
                )

            self.source_fps = cap.get(
                cv2.CAP_PROP_FPS
            )

            while not self._stop_event.is_set():

                success, frame = cap.read()

                if not success:

                    if (
                        is_webcam
                        and not self._stop_event.is_set()
                    ):

                        raise RuntimeError(
                            "Unable to read webcam frame"
                        )

                    break

                if self._stop_event.is_set():
                    break

                frame_start = perf_counter()

                # 2. Process recognition

                result = self.pipeline.process(
                    frame
                )

                # 3. Draw bounding boxes

                annotated = self.annotator.annotate(
                    frame=frame,
                    result=result
                )

                # 4. Calculate processing metrics

                processing_ms = (
                    perf_counter() - frame_start
                ) * 1000

                self.processed_frames += 1

                elapsed = (
                    perf_counter() - run_start
                )

                self.actual_fps = (
                    self.processed_frames / elapsed
                    if elapsed > 0
                    else 0.0
                )

                # 5. Create frame output

                output = RunnerFrame(
                    frame_number=result.frame_number,
                    frame=frame,
                    annotated_frame=annotated,
                    recognition=result,
                    processing_ms=processing_ms,
                    fps=self.actual_fps
                )

                # 6. Notify caller

                if on_frame is not None:

                    on_frame(output)

        except KeyboardInterrupt:

            self._stop_event.set()

            final_status = RunnerStatus.STOPPED

        except Exception as exc:

            self.error = str(exc)

            final_status = RunnerStatus.FAILED

            raise

        finally:

            try:

                if cap is not None:

                    cap.release()

            except Exception as exc:

                self.error = self.error or str(exc)

                final_status = RunnerStatus.FAILED

                raise

            finally:

                with self._state_lock:

                    self.elapsed_seconds = (
                        perf_counter() - run_start
                    )

                    self.actual_fps = (
                        self.processed_frames
                        / self.elapsed_seconds
                        if self.elapsed_seconds > 0
                        else 0.0
                    )

                    if (
                        final_status != RunnerStatus.FAILED
                        and self._stop_event.is_set()
                    ):

                        final_status = RunnerStatus.STOPPED

                    self.status = final_status
