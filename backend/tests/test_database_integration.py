
import unittest

from datetime import datetime, timezone, timedelta
from decimal import Decimal
from uuid import uuid4

from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError

from app.db.session import SessionLocal

from app.models import (
    Camera,
    RecognitionEventModel,
    ParkingSession
)


class TestDatabaseIntegration(unittest.TestCase):

    def setUp(self):

        self.db = SessionLocal()

        self.db.begin()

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
        direction="entry",
        detected_at=None,
        event_id=None
    ):

        event = RecognitionEventModel(
            id=event_id or uuid4(),
            camera_id=f"camera-{direction}-01",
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

        self.db.add(event)
        self.db.flush()

        return event


    def create_session(self, entry_event):

        parking = ParkingSession(
            entry_event_id=entry_event.id,
            plate=entry_event.plate,
            province=entry_event.province,
            plate_key=entry_event.plate_key,
            location=entry_event.location,
            entry_at=entry_event.detected_at,
            status="active",
            parking_fee=Decimal("0.00")
        )

        self.db.add(parking)
        self.db.flush()

        return parking


    def test_database_connection(self):

        result = self.db.execute(
            text("SELECT 1")
        ).scalar_one()

        self.assertEqual(result, 1)


    def test_seeded_cameras(self):

        entry = self.db.get(
            Camera,
            "camera-entry-01"
        )

        exit_camera = self.db.get(
            Camera,
            "camera-exit-01"
        )

        self.assertIsNotNone(entry)
        self.assertIsNotNone(exit_camera)

        self.assertEqual(
            entry.direction,
            "entry"
        )

        self.assertEqual(
            exit_camera.direction,
            "exit"
        )


    def test_create_recognition_event(self):

        event = self.create_event()

        saved = self.db.get(
            RecognitionEventModel,
            event.id
        )

        self.assertEqual(
            saved.plate_key,
            self.plate_key
        )

        self.assertEqual(
            saved.camera.direction,
            "entry"
        )


    def test_duplicate_event_id(self):

        event_id = uuid4()

        self.create_event(
            event_id=event_id
        )

        with self.assertRaises(IntegrityError):

            with self.db.begin_nested():

                self.create_event(
                    event_id=event_id
                )


    def test_create_parking_session(self):

        event = self.create_event()

        parking = self.create_session(event)

        saved = self.db.get(
            ParkingSession,
            parking.id
        )

        self.assertEqual(
            saved.status,
            "active"
        )

        self.assertIsNone(saved.exit_at)

        self.assertEqual(
            saved.parking_fee,
            Decimal("0.00")
        )

        self.assertEqual(
            saved.entry_event.id,
            event.id
        )


    def test_duplicate_active_session(self):

        first_event = self.create_event()

        self.create_session(first_event)

        second_event = self.create_event()

        with self.assertRaises(IntegrityError):

            with self.db.begin_nested():

                self.create_session(second_event)


    def test_complete_parking_session(self):

        entry = self.create_event()

        parking = self.create_session(entry)

        exit_event = self.create_event(
            direction="exit",
            detected_at=self.now + timedelta(
                hours=3
            )
        )

        parking.exit_event_id = exit_event.id
        parking.exit_at = exit_event.detected_at
        parking.parking_fee = Decimal("20.00")
        parking.status = "completed"

        self.db.flush()
        self.db.refresh(parking)

        self.assertEqual(
            parking.status,
            "completed"
        )

        self.assertEqual(
            parking.parking_fee,
            Decimal("20.00")
        )

        self.assertEqual(
            parking.exit_event.id,
            exit_event.id
        )


    def test_reentry_after_completed_session(self):

        entry = self.create_event()

        first_session = self.create_session(
            entry
        )

        exit_event = self.create_event(
            direction="exit",
            detected_at=self.now + timedelta(
                hours=1
            )
        )

        first_session.exit_event_id = (
            exit_event.id
        )

        first_session.exit_at = (
            exit_event.detected_at
        )

        first_session.status = "completed"

        self.db.flush()

        new_entry = self.create_event(
            detected_at=self.now + timedelta(
                hours=2
            )
        )

        self.create_session(new_entry)

        sessions = self.db.scalars(
            select(ParkingSession).where(
                ParkingSession.plate_key
                == self.plate_key
            )
        ).all()

        self.assertEqual(len(sessions), 2)

        active = [
            item
            for item in sessions
            if item.status == "active"
        ]

        self.assertEqual(len(active), 1)


    def test_invalid_parking_fee(self):

        entry = self.create_event()

        parking = self.create_session(entry)

        with self.assertRaises(IntegrityError):

            with self.db.begin_nested():

                parking.parking_fee = Decimal(
                    "-20.00"
                )

                self.db.flush()


    def test_invalid_exit_time(self):

        entry = self.create_event()

        parking = self.create_session(entry)

        exit_event = self.create_event(
            direction="exit",
            detected_at=self.now - timedelta(
                hours=1
            )
        )

        with self.assertRaises(IntegrityError):

            with self.db.begin_nested():

                parking.exit_event_id = (
                    exit_event.id
                )

                parking.exit_at = (
                    exit_event.detected_at
                )

                parking.status = "completed"

                self.db.flush()


    def test_invalid_session_state(self):

        entry = self.create_event()

        parking = self.create_session(entry)

        with self.assertRaises(IntegrityError):

            with self.db.begin_nested():

                parking.status = "completed"

                self.db.flush()


if __name__ == "__main__":
    unittest.main()
