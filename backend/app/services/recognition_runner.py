
from pathlib import Path
from time import perf_counter
from threading import Event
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

    def stop(self) -> None:

        if self.status == RunnerStatus.RUNNING:

            self.status = RunnerStatus.STOPPING

            self._stop_event.set()

    def run(
        self,
        source: str | Path | int,
        on_frame: Callable[[RunnerFrame], None] | None = None
    ) -> None:

        if self.status != RunnerStatus.IDLE:

            raise RuntimeError(
                "Runner has already been used"
            )

        self._stop_event.clear()

        self.status = RunnerStatus.RUNNING

        cap = None

        run_start = perf_counter()

        try:

            video_source = (
                str(source)
                if isinstance(source, Path)
                else source
            )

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
                    break

                frame_start = perf_counter()

                # 1. Process recognition

                result = self.pipeline.process(
                    frame
                )

                # 2. Draw bounding boxes

                annotated = self.annotator.annotate(
                    frame=frame,
                    result=result
                )

                # 3. Calculate processing metrics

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

                # 4. Create frame output

                output = RunnerFrame(
                    frame_number=result.frame_number,
                    frame=frame,
                    annotated_frame=annotated,
                    recognition=result,
                    processing_ms=processing_ms,
                    fps=self.actual_fps
                )

                # 5. Notify caller

                if on_frame is not None:

                    on_frame(output)

            self.status = (
                RunnerStatus.STOPPED
                if self._stop_event.is_set()
                else RunnerStatus.COMPLETED
            )

        except KeyboardInterrupt:

            self._stop_event.set()

            self.status = RunnerStatus.STOPPED

        except Exception as exc:

            self.error = str(exc)

            self.status = RunnerStatus.FAILED

            raise

        finally:

            if cap is not None:

                cap.release()

            self.elapsed_seconds = (
                perf_counter() - run_start
            )
