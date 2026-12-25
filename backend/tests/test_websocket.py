
import unittest

from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from app.main import app

from app.schemas.parking_result import (
    ParkingAction,
    ParkingProcessResult
)


class TestWebSocket(unittest.TestCase):

    def setUp(self):

        self.client = TestClient(app)


    def tearDown(self):

        self.client.close()


    def payload(self):

        return {
            "event_id": str(uuid4()),
            "camera_id": "camera-entry-01",
            "location": "Main Gate",
            "direction": "entry",
            "track_id": 1,
            "frame_number": 50,
            "plate": "8กธ4415",
            "province": "กรุงเทพมหานคร",
            "plate_key": "8กธ4415:กรุงเทพมหานคร",
            "plate_votes": 3,
            "province_votes": 2,
            "detected_at": datetime.now(
                timezone.utc
            ).isoformat()
        }


    def test_connection(self):

        with self.client.websocket_connect(
            "/api/v1/ws"
        ) as websocket:

            message = websocket.receive_json()

            self.assertEqual(
                message["type"],
                "connection.established"
            )


    def test_ping_pong(self):

        with self.client.websocket_connect(
            "/api/v1/ws"
        ) as websocket:

            websocket.receive_json()

            websocket.send_text("ping")

            message = websocket.receive_json()

            self.assertEqual(
                message["type"],
                "pong"
            )


    def test_session_changed_broadcast(self):

        payload = self.payload()

        from uuid import UUID

        result = ParkingProcessResult(
            event_id=UUID(payload["event_id"]),
            action=ParkingAction.SESSION_CREATED,
            session_id=uuid4(),
            parking_fee=Decimal("0.00")
        )

        with self.client as client:

            with client.websocket_connect(
                "/api/v1/ws"
            ) as websocket:

                websocket.receive_json()

                with patch(
                    "app.api.routes.recognitions.service.process_event",
                    return_value=result
                ):

                    response = client.post(
                        "/api/v1/recognitions",
                        json=payload
                    )

                self.assertEqual(
                    response.status_code,
                    200
                )

                message = websocket.receive_json()

                self.assertEqual(
                    message["type"],
                    "parking.session_changed"
                )

                self.assertEqual(
                    message["data"]["action"],
                    "session_created"
                )

                self.assertEqual(
                    message["data"]["plate"],
                    "8กธ4415"
                )


if __name__ == "__main__":
    unittest.main()
