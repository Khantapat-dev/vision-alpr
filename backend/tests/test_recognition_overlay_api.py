
import unittest

from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes.recognition_overlay import router

from app.schemas.detection_metadata import (
    DetectionBoundingBox,
    DetectionMetadata,
    DetectionSnapshot
)

from app.schemas.overlay import OverlayOptions

from app.services.recognition_manager import (
    RecognitionManager
)


class TestRecognitionOverlayAPI(unittest.TestCase):

    def setUp(self):

        self.manager = RecognitionManager()

        self.app = FastAPI()

        self.app.state.recognition_manager = self.manager

        self.app.include_router(
            router,
            prefix="/api/v1"
        )

        self.client = TestClient(self.app)

        self.base_url = "/api/v1/recognition"

        self.session_id = uuid4()

        self.default_options = (
            OverlayOptions().model_dump()
        )

    def tearDown(self):

        self.client.close()

        self.manager.shutdown()

    def publish_snapshot(self, empty=False):

        detections = ()

        if not empty:

            detections = (
                DetectionMetadata(
                    track_id=11,
                    bbox=DetectionBoundingBox(
                        x1=100,
                        y1=100,
                        x2=300,
                        y2=200
                    ),
                    confidence=0.95,
                    sharpness=850.0,
                    ocr_executed=True
                ),
            )

        snapshot = DetectionSnapshot(
            session_id=self.session_id,
            frame_number=128,
            width=960,
            height=540,
            detections=detections
        )

        self.manager._detection_buffer.begin_session(
            self.session_id
        )

        self.assertTrue(
            self.manager._detection_buffer.publish(
                snapshot
            )
        )

        return snapshot

    def get_detections(self, session_id):

        return self.client.get(
            f"{self.base_url}/detections",
            params={
                "session_id": str(session_id)
            }
        )

    # --------------------------------------------------
    # Detection API
    # --------------------------------------------------

    def test_detection_without_snapshot(self):

        response = self.get_detections(
            self.session_id
        )

        self.assertEqual(
            response.status_code,
            404
        )

    def test_get_detection_snapshot(self):

        snapshot = self.publish_snapshot()

        response = self.get_detections(
            self.session_id
        )

        self.assertEqual(
            response.status_code,
            200
        )

        self.assertEqual(
            response.json(),
            snapshot.model_dump(mode="json")
        )

    def test_empty_detection_snapshot(self):

        self.publish_snapshot(empty=True)

        response = self.get_detections(
            self.session_id
        )

        self.assertEqual(
            response.status_code,
            200
        )

        self.assertEqual(
            response.json()["detections"],
            []
        )

    def test_detection_session_mismatch(self):

        self.publish_snapshot()

        response = self.get_detections(
            uuid4()
        )

        self.assertEqual(
            response.status_code,
            404
        )

    def test_invalid_session_id(self):

        response = self.get_detections(
            "invalid-uuid"
        )

        self.assertEqual(
            response.status_code,
            422
        )

    def test_missing_session_id(self):

        response = self.client.get(
            f"{self.base_url}/detections"
        )

        self.assertEqual(
            response.status_code,
            422
        )

    def test_detection_no_cache_header(self):

        self.publish_snapshot()

        response = self.get_detections(
            self.session_id
        )

        self.assertEqual(
            response.status_code,
            200
        )

        self.assertEqual(
            response.headers["cache-control"],
            "no-store"
        )

    def test_completed_session_retains_snapshot(self):

        snapshot = self.publish_snapshot()

        self.manager._detection_buffer.end_session(
            self.session_id
        )

        response = self.get_detections(
            self.session_id
        )

        self.assertEqual(
            response.status_code,
            200
        )

        self.assertEqual(
            response.json(),
            snapshot.model_dump(mode="json")
        )

    def test_new_session_clears_old_snapshot(self):

        self.publish_snapshot()

        self.manager._detection_buffer.begin_session(
            uuid4()
        )

        response = self.get_detections(
            self.session_id
        )

        self.assertEqual(
            response.status_code,
            404
        )

    # --------------------------------------------------
    # Overlay API
    # --------------------------------------------------

    def test_get_default_overlay(self):

        response = self.client.get(
            f"{self.base_url}/overlay"
        )

        self.assertEqual(
            response.status_code,
            200
        )

        self.assertEqual(
            response.json(),
            self.default_options
        )

    def test_overlay_no_cache_header(self):

        response = self.client.get(
            f"{self.base_url}/overlay"
        )

        self.assertEqual(
            response.status_code,
            200
        )

        self.assertEqual(
            response.headers["cache-control"],
            "no-store"
        )

    def test_update_overlay(self):

        options = {
            **self.default_options,
            "enabled": False,
            "show_confidence": False
        }

        response = self.client.put(
            f"{self.base_url}/overlay",
            json=options
        )

        self.assertEqual(
            response.status_code,
            200
        )

        self.assertEqual(
            response.json(),
            options
        )

        self.assertEqual(
            self.manager.get_overlay_options().model_dump(),
            options
        )

    def test_updated_overlay_is_retained(self):

        self.client.put(
            f"{self.base_url}/overlay",
            json={"enabled": False}
        )

        response = self.client.get(
            f"{self.base_url}/overlay"
        )

        self.assertEqual(
            response.status_code,
            200
        )

        self.assertFalse(
            response.json()["enabled"]
        )

    def test_put_replaces_configuration(self):

        self.client.put(
            f"{self.base_url}/overlay",
            json={
                "enabled": False,
                "show_confidence": False
            }
        )

        response = self.client.put(
            f"{self.base_url}/overlay",
            json={
                "show_track_id": False
            }
        )

        self.assertEqual(
            response.status_code,
            200
        )

        self.assertEqual(
            response.json(),
            {
                **self.default_options,
                "show_track_id": False
            }
        )

    def test_unknown_overlay_option(self):

        response = self.client.put(
            f"{self.base_url}/overlay",
            json={
                "unknown_option": True
            }
        )

        self.assertEqual(
            response.status_code,
            422
        )

    def test_invalid_overlay_value(self):

        response = self.client.put(
            f"{self.base_url}/overlay",
            json={
                "enabled": "invalid"
            }
        )

        self.assertEqual(
            response.status_code,
            422
        )

    def test_invalid_update_preserves_options(self):

        self.client.put(
            f"{self.base_url}/overlay",
            json={"enabled": False}
        )

        previous = self.manager.get_overlay_options()

        response = self.client.put(
            f"{self.base_url}/overlay",
            json={
                "enabled": True,
                "unknown_option": True
            }
        )

        self.assertEqual(
            response.status_code,
            422
        )

        self.assertEqual(
            self.manager.get_overlay_options(),
            previous
        )

    def test_missing_overlay_request_body(self):

        response = self.client.put(
            f"{self.base_url}/overlay"
        )

        self.assertEqual(
            response.status_code,
            422
        )

    def test_reset_overlay(self):

        self.client.put(
            f"{self.base_url}/overlay",
            json={
                "enabled": False,
                "show_confidence": False
            }
        )

        response = self.client.post(
            f"{self.base_url}/overlay/reset"
        )

        self.assertEqual(
            response.status_code,
            200
        )

        self.assertEqual(
            response.json(),
            self.default_options
        )

        self.assertEqual(
            self.manager.get_overlay_options(),
            OverlayOptions()
        )


if __name__ == "__main__":
    unittest.main()
