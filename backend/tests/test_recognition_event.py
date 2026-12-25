
import unittest
from unittest.mock import patch

from app.services.plate_consensus import (
    PlateConsensusService
)

from app.services.recognition_event_service import (
    RecognitionEventService
)

from app.schemas.recognition_event import (
    CameraConfig,
    CameraDirection
)

from app.core.recognition_validation import (
    RecognitionInput,
    validate_recognition
)


class TestRecognitionEvent(unittest.TestCase):

    def setUp(self):

        self.consensus = PlateConsensusService()

        self.service = RecognitionEventService(
            camera=CameraConfig(
                camera_id="entry-01",
                location="Main Gate",
                direction=CameraDirection.ENTRY
            ),
            cooldown_seconds=30
        )


    def create_consensus(
        self,
        track_id=1,
        plate="8กธ4415",
        province="กรุงเทพมหานคร",
        observations=3
    ):

        for frame in range(1, observations + 1):

            recognition = validate_recognition(
                RecognitionInput(
                    raw_plate=plate,
                    raw_province=province,
                    plate_confidence=0.95,
                    province_confidence=0.95
                )
            )

            result = self.consensus.observe(
                track_id=track_id,
                frame_number=frame,
                recognition=recognition
            )

        return result


    def test_pending_no_event(self):

        result = self.create_consensus(
            observations=1
        )

        self.assertIsNone(
            self.service.process(result, 1)
        )


    def test_partial_no_event(self):

        result = self.create_consensus(
            province=""
        )

        self.assertIsNone(
            self.service.process(result, 3)
        )


    def test_confirmed_creates_event(self):

        result = self.create_consensus()

        event = self.service.process(result, 3)

        self.assertIsNotNone(event)

        self.assertEqual(
            event.plate_key,
            "8กธ4415:กรุงเทพมหานคร"
        )

        self.assertEqual(
            event.direction,
            CameraDirection.ENTRY
        )


    def test_duplicate_track(self):

        result = self.create_consensus()

        self.assertIsNotNone(
            self.service.process(result, 3)
        )

        self.assertIsNone(
            self.service.process(result, 4)
        )


    def test_duplicate_plate_new_track(self):

        first = self.create_consensus(track_id=1)
        second = self.create_consensus(track_id=2)

        self.assertIsNotNone(
            self.service.process(first, 3)
        )

        self.assertIsNone(
            self.service.process(second, 10)
        )


    def test_different_plate(self):

        first = self.create_consensus(
            track_id=1
        )

        second = self.create_consensus(
            track_id=2,
            plate="5กผ4774"
        )

        self.assertIsNotNone(
            self.service.process(first, 3)
        )

        self.assertIsNotNone(
            self.service.process(second, 10)
        )


    @patch(
        "app.services.recognition_event_service.monotonic"
    )
    def test_cooldown_expiration(self, clock):

        first = self.create_consensus(track_id=1)
        second = self.create_consensus(track_id=2)

        clock.return_value = 100.0

        self.assertIsNotNone(
            self.service.process(first, 3)
        )

        clock.return_value = 131.0

        self.assertIsNotNone(
            self.service.process(second, 10)
        )


    def test_separate_camera(self):

        result = self.create_consensus()

        exit_service = RecognitionEventService(
            camera=CameraConfig(
                camera_id="exit-01",
                location="Main Gate",
                direction=CameraDirection.EXIT
            )
        )

        self.assertIsNotNone(
            self.service.process(result, 3)
        )

        event = exit_service.process(result, 3)

        self.assertIsNotNone(event)

        self.assertEqual(
            event.direction,
            CameraDirection.EXIT
        )


if __name__ == "__main__":
    unittest.main()
