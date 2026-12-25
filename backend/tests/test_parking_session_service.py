
import unittest

from dataclasses import replace
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from uuid import uuid4

from sqlalchemy import select, func

from app.db.session import SessionLocal

from app.models import (
    RecognitionEventModel,
    ParkingSession
)

from app.schemas.recognition_event import (
    RecognitionEvent,
    CameraDirection
)

from app.schemas.parking_result import (
    ParkingAction
)

from app.services.parking_fee_service import (
    ParkingFeeService
)

from app.services.parking_session_service import (
    ParkingSessionService
)


class TestParkingSessionService(unittest.TestCase):

    def setUp(self):

        self.db = SessionLocal()
        self.db.begin()

        self.service = ParkingSessionService(
            fee_service=ParkingFeeService(
                free_minutes=120,
                hourly_rate=Decimal("20.00")
            )
        )

        self.now = datetime.now(timezone.utc)

        self.plate = f"TEST-{uuid4().hex[:8]}"

        self.province = "กรุงเทพมหานคร"

        self.plate_key = (
            f"{self.plate}:{self.province}"
        )


    def tearDown(self):

        self.db.rollback()
        self.db.close()


    def create_event(
        self,
        direction=CameraDirection.ENTRY,
        detected_at=None
    ):

        return RecognitionEvent(
            event_id=str(uuid4()),
            camera_id=f"camera-{direction.value}-01",
            location="Main Gate",
            direction=direction,
            track_id=1,
            frame_number=50,
            plate=self.plate,
            province=self.province,
            plate_key=self.plate_key,
            plate_votes=3,
            province_votes=2,
            detected_at=detected_at or self.now
        )


    def process(self, event):

        return self.service.process(
            self.db,
            event
        )


    def get_sessions(self):

        return self.db.scalars(
            select(ParkingSession).where(
                ParkingSession.plate_key
                == self.plate_key
            )
        ).all()


    def count_events(self):

        return self.db.scalar(
            select(func.count())
            .select_from(RecognitionEventModel)
            .where(
                RecognitionEventModel.plate_key
                == self.plate_key
            )
        )


    def test_entry_creates_session(self):

        result = self.process(
            self.create_event()
        )

        self.assertEqual(
            result.action,
            ParkingAction.SESSION_CREATED
        )

        self.assertTrue(result.session_changed)
        self.assertEqual(len(self.get_sessions()), 1)
        self.assertEqual(self.count_events(), 1)


    def test_duplicate_event(self):

        event = self.create_event()

        self.process(event)

        result = self.process(event)

        self.assertEqual(
            result.action,
            ParkingAction.DUPLICATE_EVENT
        )

        self.assertEqual(self.count_events(), 1)
        self.assertEqual(len(self.get_sessions()), 1)


    def test_duplicate_entry(self):

        self.process(self.create_event())

        result = self.process(self.create_event())

        self.assertEqual(
            result.action,
            ParkingAction.ALREADY_PARKED
        )

        self.assertEqual(len(self.get_sessions()), 1)
        self.assertEqual(self.count_events(), 2)


    def test_exit_within_free_period(self):

        self.process(self.create_event())

        result = self.process(
            self.create_event(
                direction=CameraDirection.EXIT,
                detected_at=self.now + timedelta(hours=1)
            )
        )

        self.assertEqual(
            result.action,
            ParkingAction.SESSION_COMPLETED
        )

        self.assertEqual(
            result.parking_fee,
            Decimal("0.00")
        )


    def test_exit_with_parking_fee(self):

        self.process(self.create_event())

        result = self.process(
            self.create_event(
                direction=CameraDirection.EXIT,
                detected_at=self.now + timedelta(
                    hours=3,
                    minutes=30
                )
            )
        )

        self.assertEqual(
            result.parking_fee,
            Decimal("40.00")
        )

        parking = self.get_sessions()[0]

        self.assertEqual(parking.status, "completed")
        self.assertIsNotNone(parking.exit_at)
        self.assertEqual(
            parking.parking_fee,
            Decimal("40.00")
        )


    def test_exit_without_entry(self):

        result = self.process(
            self.create_event(
                direction=CameraDirection.EXIT
            )
        )

        self.assertEqual(
            result.action,
            ParkingAction.NO_ACTIVE_SESSION
        )

        self.assertEqual(self.count_events(), 1)
        self.assertEqual(len(self.get_sessions()), 0)


    def test_exit_before_entry(self):

        self.process(self.create_event())

        result = self.process(
            self.create_event(
                direction=CameraDirection.EXIT,
                detected_at=self.now - timedelta(minutes=1)
            )
        )

        self.assertEqual(
            result.action,
            ParkingAction.INVALID_EXIT_TIME
        )

        self.assertEqual(
            self.get_sessions()[0].status,
            "active"
        )

        self.assertEqual(self.count_events(), 2)


    def test_reentry(self):

        self.process(self.create_event())

        self.process(
            self.create_event(
                direction=CameraDirection.EXIT,
                detected_at=self.now + timedelta(hours=1)
            )
        )

        result = self.process(
            self.create_event(
                detected_at=self.now + timedelta(hours=2)
            )
        )

        self.assertEqual(
            result.action,
            ParkingAction.SESSION_CREATED
        )

        self.assertEqual(len(self.get_sessions()), 2)


    def test_duplicate_exit(self):

        self.process(self.create_event())

        exit_event = self.create_event(
            direction=CameraDirection.EXIT,
            detected_at=self.now + timedelta(hours=3)
        )

        self.process(exit_event)

        result = self.process(exit_event)

        self.assertEqual(
            result.action,
            ParkingAction.DUPLICATE_EVENT
        )

        self.assertEqual(self.count_events(), 2)


    def test_unknown_camera(self):

        event = replace(
            self.create_event(),
            camera_id="unknown-camera"
        )

        with self.assertRaises(ValueError):
            self.process(event)

        self.assertEqual(self.count_events(), 0)


    def test_camera_direction_mismatch(self):

        event = replace(
            self.create_event(),
            camera_id="camera-exit-01"
        )

        with self.assertRaises(ValueError):
            self.process(event)

        self.assertEqual(self.count_events(), 0)


    def test_invalid_plate_key(self):

        event = replace(
            self.create_event(),
            plate_key="invalid-key"
        )

        with self.assertRaises(ValueError):
            self.process(event)

        self.assertEqual(self.count_events(), 0)


if __name__ == "__main__":
    unittest.main()
