
import unittest

from pathlib import Path
from threading import Event
from time import monotonic, sleep
from unittest.mock import Mock, patch

from app.schemas.recognition_control import (
    RecognitionStartRequest,
    RecognitionStatus
)

from app.schemas.recognition_runner import (
    RunnerStatus
)

from app.services.recognition_manager import (
    RecognitionManager,
    RecognitionManagerError
)

from app.services.recognition_source import (
    RecognitionSourceError
)


MODULE = "app.services.recognition_manager"


class TestRecognitionManager(unittest.TestCase):

    def setUp(self):

        self.manager = RecognitionManager()

        self.request = RecognitionStartRequest(
            source="car.mp4",
            publish=False
        )

        self.allow_initialization = Event()

        self.initialization_started = Event()

        self.allow_processing = Event()

        self.processing_started = Event()

        self.runner = Mock()

        self.runner.status = RunnerStatus.IDLE

        self.runner.processed_frames = 0

        self.runner.source_fps = 30.0

        self.runner.actual_fps = 0.0

        self.runner.elapsed_seconds = 0.0

        self.runner.error = None

        self.runner.run.side_effect = (
            self.complete_run
        )

        self.runner.stop.side_effect = (
            self.stop_runner
        )

        self.source_patcher = patch(
            f"{MODULE}.resolve_recognition_source",
            return_value=Path("car.mp4")
        )

        self.mock_source = (
            self.source_patcher.start()
        )

        self.addCleanup(
            self.source_patcher.stop
        )

        self.factory_patcher = patch(
            f"{MODULE}.create_recognition_pipeline"
        )

        self.mock_factory = (
            self.factory_patcher.start()
        )

        self.addCleanup(
            self.factory_patcher.stop
        )

        self.runner_patcher = patch(
            f"{MODULE}.RecognitionRunner",
            return_value=self.runner
        )

        self.mock_runner = (
            self.runner_patcher.start()
        )

        self.addCleanup(
            self.runner_patcher.stop
        )

        self.client_patcher = patch(
            f"{MODULE}.RecognitionAPIClient"
        )

        self.mock_client = (
            self.client_patcher.start()
        )

        self.addCleanup(
            self.client_patcher.stop
        )

        self.addCleanup(
            self.cleanup_manager
        )

    # --------------------------------------------------
    # Test Helpers
    # --------------------------------------------------

    def cleanup_manager(self):

        self.manager.stop()

        self.allow_initialization.set()

        self.allow_processing.set()

        self.assertTrue(
            self.manager.shutdown(timeout=5)
        )

    def complete_run(self, source, on_frame=None):

        if self.runner.status == RunnerStatus.STOPPING:

            self.runner.status = RunnerStatus.STOPPED

            return

        self.runner.status = RunnerStatus.COMPLETED

        self.runner.processed_frames = 205

        self.runner.actual_fps = 32.0

        self.runner.elapsed_seconds = 6.4

    def stop_runner(self):

        self.runner.status = RunnerStatus.STOPPING

    def blocked_initialization(self, **kwargs):

        self.initialization_started.set()

        if not self.allow_initialization.wait(timeout=5):

            raise TimeoutError(
                "Initialization timed out"
            )

        return Mock()

    def blocked_run(self, source, on_frame=None):

        self.runner.status = RunnerStatus.RUNNING

        self.processing_started.set()

        if not self.allow_processing.wait(timeout=5):

            raise TimeoutError(
                "Processing timed out"
            )

        if self.runner.status == RunnerStatus.STOPPING:

            self.runner.status = RunnerStatus.STOPPED

        else:

            self.complete_run(source, on_frame)

    def wait_for_status(
        self,
        expected_status,
        timeout=5
    ):

        deadline = monotonic() + timeout

        while monotonic() < deadline:

            status = self.manager.get_status()

            if status.status == expected_status:

                return status

            sleep(0.01)

        self.fail(
            f"Expected {expected_status.value}, "
            f"got {self.manager.get_status().status.value}"
        )

    # --------------------------------------------------
    # Test Cases
    # --------------------------------------------------

    def test_initial_status(self):

        status = self.manager.get_status()

        self.assertEqual(
            status.status,
            RecognitionStatus.IDLE
        )

        self.assertIsNone(status.session_id)

        self.assertEqual(
            status.metrics.processed_frames,
            0
        )

    def test_complete_session(self):

        response = self.manager.start(
            self.request
        )

        self.assertEqual(
            response.session.status,
            RecognitionStatus.STARTING
        )

        status = self.wait_for_status(
            RecognitionStatus.COMPLETED
        )

        self.assertEqual(
            status.metrics.processed_frames,
            205
        )

        self.assertIsNotNone(
            status.finished_at
        )

        self.assertIsNone(status.error)

        self.mock_factory.assert_called_once_with(
            frame_interval=5
        )

        self.mock_client.assert_not_called()

    def test_duplicate_start(self):

        self.mock_factory.side_effect = (
            self.blocked_initialization
        )

        self.manager.start(self.request)

        self.assertTrue(
            self.initialization_started.wait(timeout=5)
        )

        with self.assertRaisesRegex(
            RecognitionManagerError,
            "already active"
        ):

            self.manager.start(self.request)

        self.allow_initialization.set()

        self.wait_for_status(
            RecognitionStatus.COMPLETED
        )

    def test_stop_during_initialization(self):

        self.mock_factory.side_effect = (
            self.blocked_initialization
        )

        self.manager.start(self.request)

        self.assertTrue(
            self.initialization_started.wait(timeout=5)
        )

        response = self.manager.stop()

        self.assertEqual(
            response.session.status,
            RecognitionStatus.STOPPING
        )

        self.allow_initialization.set()

        status = self.wait_for_status(
            RecognitionStatus.STOPPED
        )

        self.assertEqual(
            status.metrics.processed_frames,
            0
        )

        self.mock_runner.assert_not_called()

    def test_stop_during_processing(self):

        self.runner.run.side_effect = (
            self.blocked_run
        )

        self.manager.start(self.request)

        self.assertTrue(
            self.processing_started.wait(timeout=5)
        )

        response = self.manager.stop()

        self.assertEqual(
            response.session.status,
            RecognitionStatus.STOPPING
        )

        self.allow_processing.set()

        self.wait_for_status(
            RecognitionStatus.STOPPED
        )

        self.runner.stop.assert_called_once()

    def test_initialization_failure(self):

        self.mock_factory.side_effect = RuntimeError(
            "Model initialization failed"
        )

        self.manager.start(self.request)

        status = self.wait_for_status(
            RecognitionStatus.FAILED
        )

        self.assertEqual(
            status.error,
            "Model initialization failed"
        )

        self.assertIsNotNone(
            status.finished_at
        )

    def test_runner_failure(self):

        self.runner.run.side_effect = RuntimeError(
            "Recognition failed"
        )

        self.manager.start(self.request)

        status = self.wait_for_status(
            RecognitionStatus.FAILED
        )

        self.assertEqual(
            status.error,
            "Recognition failed"
        )

    def test_invalid_source(self):

        self.mock_source.side_effect = (
            RecognitionSourceError(
                "Invalid video source"
            )
        )

        with self.assertRaises(
            RecognitionSourceError
        ):

            self.manager.start(self.request)

        self.assertEqual(
            self.manager.get_status().status,
            RecognitionStatus.IDLE
        )

        self.mock_factory.assert_not_called()

    def test_status_snapshot_is_independent(self):

        snapshot = self.manager.get_status()

        snapshot.metrics.processed_frames = 999

        snapshot.status = RecognitionStatus.FAILED

        actual = self.manager.get_status()

        self.assertEqual(
            actual.metrics.processed_frames,
            0
        )

        self.assertEqual(
            actual.status,
            RecognitionStatus.IDLE
        )

    def test_stop_when_idle(self):

        response = self.manager.stop()

        self.assertEqual(
            response.session.status,
            RecognitionStatus.IDLE
        )

    def test_shutdown_prevents_new_session(self):

        self.assertTrue(
            self.manager.shutdown()
        )

        with self.assertRaisesRegex(
            RecognitionManagerError,
            "shutting down"
        ):

            self.manager.start(self.request)

    def test_api_client_is_closed(self):

        request = self.request.model_copy(
            update={"publish": True}
        )

        self.manager.start(request)

        self.wait_for_status(
            RecognitionStatus.COMPLETED
        )

        self.mock_client.assert_called_once()

        self.mock_client.return_value.close.assert_called_once()


if __name__ == "__main__":

    unittest.main()
