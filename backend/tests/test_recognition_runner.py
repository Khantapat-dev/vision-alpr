
import unittest

from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from app.services.recognition_runner import RecognitionRunner
from app.schemas.recognition_runner import RunnerStatus


class TestRecognitionRunner(unittest.TestCase):

    def setUp(self):

        self.frame = np.zeros(
            (480, 640, 3),
            dtype=np.uint8
        )

        self.pipeline = Mock()

        self.pipeline.process.side_effect = [
            SimpleNamespace(
                frame_number=index,
                observations=[]
            )
            for index in range(1, 4)
        ]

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
            (True, self.frame.copy()),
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

    def test_initial_status(self):

        self.assertEqual(
            self.runner.status,
            RunnerStatus.IDLE
        )

        self.assertEqual(
            self.runner.processed_frames,
            0
        )

        self.assertIsNone(
            self.runner.error
        )

    def test_complete_video(self):

        callback = Mock()

        self.runner.run(
            source="test.mp4",
            on_frame=callback
        )

        self.assertEqual(
            self.runner.status,
            RunnerStatus.COMPLETED
        )

        self.assertEqual(
            self.runner.processed_frames,
            3
        )

        self.assertEqual(
            callback.call_count,
            3
        )

        self.assertEqual(
            self.runner.source_fps,
            30.0
        )

        self.assertEqual(
            self.pipeline.process.call_count,
            3
        )

        self.assertEqual(
            self.annotator.annotate.call_count,
            3
        )

        self.capture.release.assert_called_once()

    def test_frame_callback(self):

        outputs = []

        self.runner.run(
            source="test.mp4",
            on_frame=outputs.append
        )

        self.assertEqual(
            len(outputs),
            3
        )

        self.assertEqual(
            [output.frame_number for output in outputs],
            [1, 2, 3]
        )

        for output in outputs:

            self.assertEqual(
                output.frame.shape,
                (480, 640, 3)
            )

            self.assertEqual(
                output.annotated_frame.shape,
                (480, 640, 3)
            )

            self.assertGreaterEqual(
                output.processing_ms,
                0
            )

            self.assertGreater(
                output.fps,
                0
            )

    def test_stop_runner(self):

        def on_frame(output):

            self.runner.stop()

            self.assertEqual(
                self.runner.status,
                RunnerStatus.STOPPING
            )

        self.runner.run(
            source="test.mp4",
            on_frame=on_frame
        )

        self.assertEqual(
            self.runner.status,
            RunnerStatus.STOPPED
        )

        self.assertEqual(
            self.runner.processed_frames,
            1
        )

        self.capture.release.assert_called_once()

    def test_invalid_source(self):

        self.capture.isOpened.return_value = False

        with self.assertRaises(RuntimeError):

            self.runner.run(
                source="invalid.mp4"
            )

        self.assertEqual(
            self.runner.status,
            RunnerStatus.FAILED
        )

        self.assertIsNotNone(
            self.runner.error
        )

        self.capture.release.assert_called_once()

    def test_pipeline_error(self):

        self.pipeline.process.side_effect = (
            RuntimeError("Pipeline failed")
        )

        with self.assertRaises(RuntimeError):

            self.runner.run(
                source="test.mp4"
            )

        self.assertEqual(
            self.runner.status,
            RunnerStatus.FAILED
        )

        self.assertEqual(
            self.runner.error,
            "Pipeline failed"
        )

        self.capture.release.assert_called_once()

    def test_keyboard_interrupt(self):

        self.pipeline.process.side_effect = (
            KeyboardInterrupt()
        )

        self.runner.run(
            source="test.mp4"
        )

        self.assertEqual(
            self.runner.status,
            RunnerStatus.STOPPED
        )

        self.capture.release.assert_called_once()

    def test_runner_cannot_be_reused(self):

        self.runner.run(
            source="test.mp4"
        )

        with self.assertRaises(RuntimeError):

            self.runner.run(
                source="another.mp4"
            )

        self.assertEqual(
            self.runner.status,
            RunnerStatus.COMPLETED
        )

        self.mock_video_capture.assert_called_once()


if __name__ == "__main__":
    unittest.main()
