import unittest

from unittest.mock import MagicMock, patch

from app.schemas.recognition_control import (
    RecognitionStartRequest
)

from app.schemas.recognition_runner import (
    RunnerStatus
)

from app.services.recognition_source import (
    RecognitionSourceError,
    resolve_recognition_source
)

from app.services.recognition_runner import (
    RecognitionRunner
)


class TestWebcamSource(unittest.TestCase):

    def test_default_webcam(self):

        request = RecognitionStartRequest(
            source_type="webcam",
            source="0"
        )

        source = resolve_recognition_source(request)

        self.assertEqual(source, 0)
        self.assertIsInstance(source, int)

    def test_supported_camera_indexes(self):

        for index in range(4):

            with self.subTest(index=index):

                request = RecognitionStartRequest(
                    source_type="webcam",
                    source=str(index)
                )

                self.assertEqual(
                    resolve_recognition_source(request),
                    index
                )

    def test_invalid_camera_indexes(self):

        invalid_sources = [
            "-1",
            "4",
            "99",
            "camera",
            "car.mp4",
            "0.5",
            "../0",
            "/dev/video0",
            "00"
        ]

        for source in invalid_sources:

            with self.subTest(source=source):

                request = RecognitionStartRequest(
                    source_type="webcam",
                    source=source
                )

                with self.assertRaises(
                    RecognitionSourceError
                ):

                    resolve_recognition_source(request)

    @patch(
        "app.services.recognition_runner.cv2.VideoCapture"
    )
    def test_camera_open_failure(self, capture):

        cap = capture.return_value
        cap.isOpened.return_value = False

        runner = RecognitionRunner(
            pipeline=MagicMock(),
            annotator=MagicMock()
        )

        with self.assertRaises(RuntimeError):

            runner.run(0)

        self.assertEqual(
            runner.status,
            RunnerStatus.FAILED
        )

        cap.release.assert_called_once()

    @patch(
        "app.services.recognition_runner.cv2.VideoCapture"
    )
    def test_camera_read_failure(self, capture):

        cap = capture.return_value

        cap.isOpened.return_value = True
        cap.get.return_value = 15.0
        cap.read.return_value = (False, None)

        runner = RecognitionRunner(
            pipeline=MagicMock(),
            annotator=MagicMock()
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Unable to read webcam frame"
        ):

            runner.run(0)

        self.assertEqual(
            runner.status,
            RunnerStatus.FAILED
        )

        cap.release.assert_called_once()

    @patch(
        "app.services.recognition_runner.cv2.VideoCapture"
    )
    def test_stop_camera(self, capture):

        cap = capture.return_value

        cap.isOpened.return_value = True
        cap.get.return_value = 15.0

        runner = RecognitionRunner(
            pipeline=MagicMock(),
            annotator=MagicMock()
        )

        def stop_during_read():

            runner.stop()

            return False, None

        cap.read.side_effect = stop_during_read

        runner.run(0)

        self.assertEqual(
            runner.status,
            RunnerStatus.STOPPED
        )

        cap.release.assert_called_once()


if __name__ == "__main__":

    unittest.main()
