
import unittest

from unittest.mock import Mock
from uuid import uuid4

import cv2
import numpy as np

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes.streaming import router

from app.core.config import settings

from app.services.frame_buffer import FrameBuffer


class TestStreamingAPI(unittest.TestCase):

    def setUp(self):

        self.buffer = FrameBuffer()

        self.manager = Mock()

        self.manager.get_stream_snapshot.side_effect = (
            self.buffer.get_snapshot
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

        self.base_url = (
            "/api/v1/recognition/stream"
        )

        self.session_id = uuid4()

        image = np.zeros(
            (540, 960, 3),
            dtype=np.uint8
        )

        success, encoded = cv2.imencode(
            ".jpg",
            image
        )

        self.assertTrue(success)

        self.jpeg_bytes = encoded.tobytes()

    def begin_session(self):

        self.buffer.begin_session(
            self.session_id
        )

    def publish_frame(self):

        self.buffer.publish(
            session_id=self.session_id,
            frame_number=1,
            jpeg_bytes=self.jpeg_bytes,
            width=960,
            height=540
        )

    def complete_session(self):

        self.begin_session()

        self.publish_frame()

        self.buffer.end_session(
            self.session_id
        )

    # --------------------------------------------------
    # Streaming Status
    # --------------------------------------------------

    def test_initial_stream_status(self):

        response = self.client.get(
            f"{self.base_url}/status"
        )

        self.assertEqual(
            response.status_code, 200
        )

        data = response.json()

        self.assertIsNone(data["session_id"])

        self.assertFalse(data["active"])

        self.assertFalse(data["has_frame"])

        self.assertEqual(data["sequence"], 0)

        self.assertEqual(data["frame_number"], 0)

        self.assertIsNone(data["width"])

        self.assertIsNone(data["height"])

    def test_active_session_without_frame(self):

        self.begin_session()

        response = self.client.get(
            f"{self.base_url}/status"
        )

        data = response.json()

        self.assertEqual(
            data["session_id"],
            str(self.session_id)
        )

        self.assertTrue(data["active"])

        self.assertFalse(data["has_frame"])

    def test_active_session_with_frame(self):

        self.begin_session()

        self.publish_frame()

        response = self.client.get(
            f"{self.base_url}/status"
        )

        data = response.json()

        self.assertTrue(data["active"])

        self.assertTrue(data["has_frame"])

        self.assertEqual(data["sequence"], 1)

        self.assertEqual(data["frame_number"], 1)

        self.assertEqual(data["width"], 960)

        self.assertEqual(data["height"], 540)

    def test_completed_session_status(self):

        self.complete_session()

        response = self.client.get(
            f"{self.base_url}/status"
        )

        data = response.json()

        self.assertFalse(data["active"])

        self.assertTrue(data["has_frame"])

    def test_stream_configuration(self):

        response = self.client.get(
            f"{self.base_url}/status"
        )

        data = response.json()

        self.assertEqual(
            data["max_fps"],
            settings.streaming_max_fps
        )

        self.assertEqual(
            data["jpeg_quality"],
            settings.streaming_jpeg_quality
        )

    # --------------------------------------------------
    # Latest JPEG Frame
    # --------------------------------------------------

    def test_latest_frame_not_available(self):

        response = self.client.get(
            f"{self.base_url}/frame"
        )

        self.assertEqual(
            response.status_code, 404
        )

    def test_latest_frame_response(self):

        self.complete_session()

        response = self.client.get(
            f"{self.base_url}/frame"
        )

        self.assertEqual(
            response.status_code, 200
        )

        self.assertEqual(
            response.headers["content-type"],
            "image/jpeg"
        )

        self.assertEqual(
            response.content,
            self.jpeg_bytes
        )

    def test_latest_frame_is_decodable(self):

        self.complete_session()

        response = self.client.get(
            f"{self.base_url}/frame"
        )

        decoded = cv2.imdecode(
            np.frombuffer(
                response.content,
                dtype=np.uint8
            ),
            cv2.IMREAD_COLOR
        )

        self.assertIsNotNone(decoded)

        self.assertEqual(
            decoded.shape,
            (540, 960, 3)
        )

    def test_latest_frame_headers(self):

        self.complete_session()

        response = self.client.get(
            f"{self.base_url}/frame"
        )

        self.assertEqual(
            response.headers["x-session-id"],
            str(self.session_id)
        )

        self.assertEqual(
            response.headers["x-frame-number"],
            "1"
        )

        self.assertEqual(
            response.headers["x-frame-sequence"],
            "1"
        )

        self.assertIn(
            "no-store",
            response.headers["cache-control"]
        )

    def test_latest_frame_session_mismatch(self):

        self.complete_session()

        response = self.client.get(
            f"{self.base_url}/frame",
            params={
                "session_id": str(uuid4())
            }
        )

        self.assertEqual(
            response.status_code, 404
        )

    def test_latest_frame_matching_session(self):

        self.complete_session()

        response = self.client.get(
            f"{self.base_url}/frame",
            params={
                "session_id": str(
                    self.session_id
                )
            }
        )

        self.assertEqual(
            response.status_code, 200
        )

    # --------------------------------------------------
    # MJPEG Streaming
    # --------------------------------------------------

    def test_stream_without_session(self):

        response = self.client.get(
            self.base_url
        )

        self.assertEqual(
            response.status_code, 404
        )

    def test_stream_without_available_frames(self):

        self.begin_session()

        self.buffer.end_session(
            self.session_id
        )

        response = self.client.get(
            self.base_url
        )

        self.assertEqual(
            response.status_code, 404
        )

    def test_stream_session_mismatch(self):

        self.complete_session()

        response = self.client.get(
            self.base_url,
            params={
                "session_id": str(uuid4())
            }
        )

        self.assertEqual(
            response.status_code, 404
        )

    def test_invalid_session_id(self):

        response = self.client.get(
            self.base_url,
            params={
                "session_id": "invalid-uuid"
            }
        )

        self.assertEqual(
            response.status_code, 422
        )

    def test_completed_mjpeg_stream(self):

        self.complete_session()

        response = self.client.get(
            self.base_url,
            params={
                "session_id": str(
                    self.session_id
                )
            }
        )

        self.assertEqual(
            response.status_code, 200
        )

        self.assertIn(
            "multipart/x-mixed-replace",
            response.headers["content-type"]
        )

        self.assertIn(
            "boundary=frame",
            response.headers["content-type"]
        )

        self.assertIn(
            self.jpeg_bytes,
            response.content
        )

        self.assertTrue(
            response.content.endswith(
                b"--frame--\r\n"
            )
        )

    def test_mjpeg_no_cache_headers(self):

        self.complete_session()

        response = self.client.get(
            self.base_url
        )

        self.assertIn(
            "no-store",
            response.headers["cache-control"]
        )

        self.assertEqual(
            response.headers["x-accel-buffering"],
            "no"
        )


if __name__ == "__main__":

    unittest.main()
