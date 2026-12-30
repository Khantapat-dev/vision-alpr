
import unittest

from unittest.mock import Mock
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes.recognition_control import router

from app.schemas.recognition_control import (
    RecognitionStartRequest,
    RecognitionStatus,
    RecognitionStatusResponse,
    RecognitionControlResponse
)

from app.services.recognition_manager import (
    RecognitionManager,
    RecognitionManagerError
)

from app.services.recognition_source import (
    RecognitionSourceError
)


class TestRecognitionControlAPI(unittest.TestCase):

    def setUp(self):

        self.manager = Mock(
            spec=RecognitionManager
        )

        self.app = FastAPI()

        self.app.state.recognition_manager = (
            self.manager
        )

        self.app.include_router(
            router,
            prefix="/api/v1"
        )

        self.client = TestClient(self.app)

        self.addCleanup(self.client.close)

        self.base_url = "/api/v1/recognition"

        self.session_id = uuid4()

        self.payload = {
            "source_type": "video",
            "source": "car.mp4",
            "direction": "entry",
            "frame_interval": 5,
            "publish": False
        }

        self.manager.get_status.return_value = (
            RecognitionStatusResponse()
        )

        self.manager.start.return_value = (
            RecognitionControlResponse(
                message="Recognition session started",
                session=RecognitionStatusResponse(
                    session_id=self.session_id,
                    status=RecognitionStatus.STARTING,
                    source_type="video",
                    source="car.mp4",
                    direction="entry",
                    frame_interval=5,
                    publish=False
                )
            )
        )

        self.manager.stop.return_value = (
            RecognitionControlResponse(
                message="Recognition stop requested",
                session=RecognitionStatusResponse(
                    session_id=self.session_id,
                    status=RecognitionStatus.STOPPING
                )
            )
        )

    # --------------------------------------------------
    # Status Endpoint
    # --------------------------------------------------

    def test_get_initial_status(self):

        response = self.client.get(
            f"{self.base_url}/status"
        )

        self.assertEqual(
            response.status_code,
            200
        )

        data = response.json()

        self.assertEqual(
            data["status"],
            "idle"
        )

        self.assertIsNone(
            data["session_id"]
        )

        self.assertEqual(
            data["metrics"]["processed_frames"],
            0
        )

        self.manager.get_status.assert_called_once()

    def test_get_running_status(self):

        session = RecognitionStatusResponse(
            session_id=self.session_id,
            status=RecognitionStatus.RUNNING,
            source="car.mp4"
        )

        session.metrics.processed_frames = 50

        session.metrics.actual_fps = 32.5

        self.manager.get_status.return_value = (
            session
        )

        response = self.client.get(
            f"{self.base_url}/status"
        )

        self.assertEqual(
            response.status_code,
            200
        )

        data = response.json()

        self.assertEqual(
            data["status"],
            "running"
        )

        self.assertEqual(
            data["session_id"],
            str(self.session_id)
        )

        self.assertEqual(
            data["metrics"]["processed_frames"],
            50
        )

        self.assertEqual(
            data["metrics"]["actual_fps"],
            32.5
        )

    # --------------------------------------------------
    # Start Endpoint
    # --------------------------------------------------

    def test_start_recognition(self):

        response = self.client.post(
            f"{self.base_url}/start",
            json=self.payload
        )

        self.assertEqual(
            response.status_code,
            202
        )

        data = response.json()

        self.assertEqual(
            data["session"]["status"],
            "starting"
        )

        self.assertEqual(
            data["session"]["session_id"],
            str(self.session_id)
        )

        self.manager.start.assert_called_once_with(
            RecognitionStartRequest(
                **self.payload
            )
        )

    def test_duplicate_start(self):

        self.manager.start.side_effect = (
            RecognitionManagerError(
                "A recognition session is already active"
            )
        )

        response = self.client.post(
            f"{self.base_url}/start",
            json=self.payload
        )

        self.assertEqual(
            response.status_code,
            409
        )

        self.assertEqual(
            response.json()["detail"],
            "A recognition session is already active"
        )

    def test_invalid_source(self):

        self.manager.start.side_effect = (
            RecognitionSourceError(
                "Video source not found: missing.mp4"
            )
        )

        response = self.client.post(
            f"{self.base_url}/start",
            json={
                **self.payload,
                "source": "missing.mp4"
            }
        )

        self.assertEqual(
            response.status_code,
            422
        )

        self.assertEqual(
            response.json()["detail"],
            "Video source not found: missing.mp4"
        )

    # --------------------------------------------------
    # Request Validation
    # --------------------------------------------------

    def test_invalid_request_payload(self):

        cases = [
            {"source": ""},
            {"frame_interval": 0},
            {"direction": "unknown"},
            {"source_type": "unknown"}
        ]

        for overrides in cases:

            with self.subTest(overrides=overrides):

                response = self.client.post(
                    f"{self.base_url}/start",
                    json={
                        **self.payload,
                        **overrides
                    }
                )

                self.assertEqual(
                    response.status_code,
                    422
                )

        self.manager.start.assert_not_called()

    def test_missing_request_body(self):

        response = self.client.post(
            f"{self.base_url}/start"
        )

        self.assertEqual(
            response.status_code,
            422
        )

        self.manager.start.assert_not_called()

    # --------------------------------------------------
    # Stop Endpoint
    # --------------------------------------------------

    def test_stop_recognition(self):

        response = self.client.post(
            f"{self.base_url}/stop"
        )

        self.assertEqual(
            response.status_code,
            200
        )

        self.assertEqual(
            response.json()["session"]["status"],
            "stopping"
        )

        self.manager.stop.assert_called_once()

    def test_stop_when_idle(self):

        self.manager.stop.return_value = (
            RecognitionControlResponse(
                message="No active recognition session",
                session=RecognitionStatusResponse()
            )
        )

        response = self.client.post(
            f"{self.base_url}/stop"
        )

        self.assertEqual(
            response.status_code,
            200
        )

        data = response.json()

        self.assertEqual(
            data["session"]["status"],
            "idle"
        )

        self.assertEqual(
            data["message"],
            "No active recognition session"
        )

    def test_stop_when_completed(self):

        self.manager.stop.return_value = (
            RecognitionControlResponse(
                message="No active recognition session",
                session=RecognitionStatusResponse(
                    session_id=self.session_id,
                    status=RecognitionStatus.COMPLETED
                )
            )
        )

        response = self.client.post(
            f"{self.base_url}/stop"
        )

        self.assertEqual(
            response.status_code,
            200
        )

        self.assertEqual(
            response.json()["session"]["status"],
            "completed"
        )


if __name__ == "__main__":

    unittest.main()
