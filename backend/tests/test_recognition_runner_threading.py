
import unittest

from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from app.services.recognition_runner import (
    RecognitionRunner
)

from app.schemas.recognition_runner import (
    RunnerStatus
)


class TestRecognitionRunnerThreading(unittest.TestCase):

    def setUp(self):

        self.frame = np.zeros(
            (480, 640, 3),
            dtype=np.uint8
        )

        self.pipeline = Mock()

        self.pipeline.process.return_value = (
            SimpleNamespace(
                frame_number=1,
                observations=[]
            )
        )

        self.annotator = Mock()

        self.annotator.annotate.return_value = (
            self.frame.copy()
        )

        self.runner = RecognitionRunner(
            pipeline=self.pipeline,
            annotator=self.annotator
        )

        self.capture = Mock()

        self.capture.isOpened.return_value = True

        self.capture.get.return_value = 30.0

        self.capture.read.side_effect = [
            (True, self.frame.copy()),
            (False, None)
        ]

        self.capture_patcher = patch(
            "app.services.recognition_runner.cv2.VideoCapture",
            return_value=self.capture
        )

        self.mock_video_capture = (
            self.capture_patcher.start()
        )

        self.addCleanup(
            self.capture_patcher.stop
        )

    def start_blocked_worker(self):

        processing_started = Event()

        allow_processing = Event()

        worker_errors = []

        def process(frame):

            processing_started.set()

            if not allow_processing.wait(timeout=5):

                raise TimeoutError(
                    "Processing wait timed out"
                )

            return SimpleNamespace(
                frame_number=1,
                observations=[]
            )

        self.pipeline.process.side_effect = process

        def run_worker():

            try:

                self.runner.run(
                    source="test.mp4"
                )

            except BaseException as exc:

                worker_errors.append(exc)

        worker = Thread(
            target=run_worker,
            daemon=True
        )

        def cleanup():

            self.runner.stop()

            allow_processing.set()

            worker.join(timeout=5)

            self.assertFalse(
                worker.is_alive()
            )

        worker.start()

        self.addCleanup(cleanup)

        self.assertTrue(
            processing_started.wait(timeout=5)
        )

        return (
            worker,
            allow_processing,
            worker_errors
        )

    def test_stop_before_run(self):

        self.runner.stop()

        self.assertEqual(
            self.runner.status,
            RunnerStatus.STOPPING
        )

        self.runner.run(
            source="test.mp4"
        )

        self.assertEqual(
            self.runner.status,
            RunnerStatus.STOPPED
        )

        self.assertEqual(
            self.runner.processed_frames,
            0
        )

        self.mock_video_capture.assert_not_called()

        self.pipeline.process.assert_not_called()

    def test_stop_from_another_thread(self):

        worker, allow_processing, errors = (
            self.start_blocked_worker()
        )

        self.assertEqual(
            self.runner.status,
            RunnerStatus.RUNNING
        )

        self.runner.stop()

        self.assertEqual(
            self.runner.status,
            RunnerStatus.STOPPING
        )

        allow_processing.set()

        worker.join(timeout=5)

        self.assertFalse(
            worker.is_alive()
        )

        self.assertEqual(errors, [])

        self.assertEqual(
            self.runner.status,
            RunnerStatus.STOPPED
        )

        self.assertEqual(
            self.runner.processed_frames,
            1
        )

        self.capture.release.assert_called_once()

    def test_concurrent_run(self):

        worker, allow_processing, errors = (
            self.start_blocked_worker()
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Runner has already been used"
        ):

            self.runner.run(
                source="another.mp4"
            )

        self.assertEqual(
            self.runner.status,
            RunnerStatus.RUNNING
        )

        self.mock_video_capture.assert_called_once()

        allow_processing.set()

        worker.join(timeout=5)

        self.assertFalse(
            worker.is_alive()
        )

        self.assertEqual(errors, [])

        self.assertEqual(
            self.runner.status,
            RunnerStatus.COMPLETED
        )

        self.capture.release.assert_called_once()

    def test_repeated_stop(self):

        worker, allow_processing, errors = (
            self.start_blocked_worker()
        )

        for _ in range(5):

            self.runner.stop()

        self.assertEqual(
            self.runner.status,
            RunnerStatus.STOPPING
        )

        allow_processing.set()

        worker.join(timeout=5)

        self.assertFalse(
            worker.is_alive()
        )

        self.assertEqual(errors, [])

        self.assertEqual(
            self.runner.status,
            RunnerStatus.STOPPED
        )

        self.runner.stop()

        self.assertEqual(
            self.runner.status,
            RunnerStatus.STOPPED
        )

        self.capture.release.assert_called_once()

    def test_stop_after_completion(self):

        self.runner.run(
            source="test.mp4"
        )

        self.assertEqual(
            self.runner.status,
            RunnerStatus.COMPLETED
        )

        self.runner.stop()

        self.assertEqual(
            self.runner.status,
            RunnerStatus.COMPLETED
        )

        self.capture.release.assert_called_once()


if __name__ == "__main__":

    unittest.main()
