
import unittest

from datetime import datetime, timezone, timedelta
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from app.main import app
from app.db.session import get_db, SessionLocal


class TestAPI(unittest.TestCase):

    def setUp(self):

        self.db = SessionLocal()
        self.db.begin()

        app.dependency_overrides[get_db] = (
            self.override_db
        )

        self.client = TestClient(app)

        self.now = datetime.now(timezone.utc)

        self.plate = f"TEST-{uuid4().hex[:8]}"

        self.province = "กรุงเทพมหานคร"

        self.plate_key = (
            f"{self.plate}:{self.province}"
        )

        self.patcher = patch(
            "app.api.routes.recognitions.service.process_event",
            side_effect=self.process_event
        )

        self.patcher.start()


    def tearDown(self):

        self.patcher.stop()

        app.dependency_overrides.clear()

        self.client.close()

        self.db.rollback()
        self.db.close()


    def override_db(self):

        yield self.db


    def process_event(self, event):

        from app.api.routes.recognitions import service

        return service.process(self.db, event)


    def payload(
        self,
        direction="entry",
        detected_at=None
    ):

        return {
            "event_id": str(uuid4()),
            "camera_id": f"camera-{direction}-01",
            "location": "Main Gate",
            "direction": direction,
            "track_id": 1,
            "frame_number": 50,
            "plate": self.plate,
            "province": self.province,
            "plate_key": self.plate_key,
            "plate_votes": 3,
            "province_votes": 2,
            "detected_at": (
                detected_at or self.now
            ).isoformat()
        }


    def test_health(self):

        response = self.client.get(
            "/api/v1/health"
        )

        self.assertEqual(response.status_code, 200)


    def test_database_health(self):

        response = self.client.get(
            "/api/v1/health/database"
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["database"],
            "connected"
        )


    def test_get_cameras(self):

        response = self.client.get(
            "/api/v1/cameras"
        )

        self.assertEqual(response.status_code, 200)

        ids = [
            item["id"]
            for item in response.json()
        ]

        self.assertIn("camera-entry-01", ids)
        self.assertIn("camera-exit-01", ids)


    def test_create_recognition(self):

        response = self.client.post(
            "/api/v1/recognitions",
            json=self.payload()
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["action"],
            "session_created"
        )


    def test_duplicate_recognition(self):

        payload = self.payload()

        self.client.post(
            "/api/v1/recognitions",
            json=payload
        )

        response = self.client.post(
            "/api/v1/recognitions",
            json=payload
        )

        self.assertEqual(
            response.json()["action"],
            "duplicate_event"
        )


    def test_invalid_payload(self):

        payload = self.payload()

        payload["frame_number"] = 0

        response = self.client.post(
            "/api/v1/recognitions",
            json=payload
        )

        self.assertEqual(response.status_code, 422)


    def test_unknown_camera(self):

        payload = self.payload()

        payload["camera_id"] = "unknown-camera"

        response = self.client.post(
            "/api/v1/recognitions",
            json=payload
        )

        self.assertEqual(response.status_code, 422)


    def test_get_recognitions(self):

        self.client.post(
            "/api/v1/recognitions",
            json=self.payload()
        )

        response = self.client.get(
            "/api/v1/recognitions",
            params={"search": self.plate}
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["total"], 1
        )


    def test_get_parking_sessions(self):

        self.client.post(
            "/api/v1/recognitions",
            json=self.payload()
        )

        response = self.client.get(
            "/api/v1/parking/sessions",
            params={
                "search": self.plate,
                "status": "active"
            }
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["total"], 1)

        self.assertEqual(
            data["items"][0]["plate"],
            self.plate
        )


    def test_complete_parking_session(self):

        self.client.post(
            "/api/v1/recognitions",
            json=self.payload(
                detected_at=self.now - timedelta(hours=3)
            )
        )

        response = self.client.post(
            "/api/v1/recognitions",
            json=self.payload(direction="exit")
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["action"],
            "session_completed"
        )

        self.assertEqual(
            response.json()["parking_fee"],
            "20.00"
        )


    def test_parking_summary(self):

        before = self.client.get(
            "/api/v1/parking/summary"
        ).json()

        self.client.post(
            "/api/v1/recognitions",
            json=self.payload()
        )

        response = self.client.get(
            "/api/v1/parking/summary"
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["active_sessions"],
            before["active_sessions"] + 1
        )


    def test_invalid_pagination(self):

        response = self.client.get(
            "/api/v1/parking/sessions",
            params={"page": 0}
        )

        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
