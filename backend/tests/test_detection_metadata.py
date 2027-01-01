
import unittest

from uuid import uuid4

from pydantic import ValidationError

from app.schemas.consensus import ConsensusStatus

from app.schemas.detection_metadata import (
    DetectionBoundingBox,
    DetectionMetadata,
    DetectionSnapshot
)


class TestDetectionMetadata(unittest.TestCase):

    def setUp(self):

        self.session_id = uuid4()

        self.bbox = DetectionBoundingBox(
            x1=100,
            y1=100,
            x2=300,
            y2=200
        )

        self.detection = DetectionMetadata(
            track_id=1,
            bbox=self.bbox,
            confidence=0.95,
            sharpness=850.0,
            status=ConsensusStatus.CONFIRMED,
            ocr_executed=True
        )

    def make_snapshot(self, **overrides):

        data = {
            "session_id": self.session_id,
            "frame_number": 1,
            "width": 960,
            "height": 540,
            "detections": (self.detection,)
        }

        data.update(overrides)

        return DetectionSnapshot(**data)

    def test_valid_bounding_box(self):

        self.assertEqual(self.bbox.x1, 100)
        self.assertEqual(self.bbox.x2, 300)

    def test_invalid_bounding_box(self):

        with self.assertRaises(ValidationError):

            DetectionBoundingBox(
                x1=300,
                y1=100,
                x2=100,
                y2=200
            )

    def test_zero_area_bounding_box(self):

        with self.assertRaises(ValidationError):

            DetectionBoundingBox(
                x1=100,
                y1=100,
                x2=100,
                y2=200
            )

    def test_negative_coordinates(self):

        with self.assertRaises(ValidationError):

            DetectionBoundingBox(
                x1=-1,
                y1=100,
                x2=300,
                y2=200
            )

    def test_invalid_confidence(self):

        for confidence in (-0.1, 1.1):

            with self.subTest(confidence=confidence):

                data = self.detection.model_dump()

                data["confidence"] = confidence

                with self.assertRaises(ValidationError):

                    DetectionMetadata(**data)

    def test_invalid_sharpness(self):

        for sharpness in (
            -1.0,
            float("inf"),
            float("nan")
        ):

            with self.subTest(sharpness=sharpness):

                data = self.detection.model_dump()

                data["sharpness"] = sharpness

                with self.assertRaises(ValidationError):

                    DetectionMetadata(**data)

    def test_negative_track_id(self):

        data = self.detection.model_dump()

        data["track_id"] = -1

        with self.assertRaises(ValidationError):

            DetectionMetadata(**data)

    def test_default_detection_status(self):

        detection = DetectionMetadata(
            track_id=2,
            bbox=self.bbox,
            confidence=0.8,
            sharpness=500.0
        )

        self.assertEqual(
            detection.status,
            ConsensusStatus.PENDING
        )

        self.assertFalse(detection.ocr_executed)

    def test_snapshot_counts(self):

        pending = DetectionMetadata(
            track_id=2,
            bbox=self.bbox,
            confidence=0.7,
            sharpness=400.0
        )

        snapshot = self.make_snapshot(
            detections=(
                self.detection,
                pending
            )
        )

        self.assertEqual(
            snapshot.total_detections,
            2
        )

        self.assertEqual(
            snapshot.confirmed_detections,
            1
        )

    def test_empty_snapshot(self):

        snapshot = self.make_snapshot(
            detections=()
        )

        self.assertEqual(
            snapshot.total_detections,
            0
        )

        self.assertEqual(
            snapshot.confirmed_detections,
            0
        )

    def test_duplicate_track_ids(self):

        with self.assertRaises(ValidationError):

            self.make_snapshot(
                detections=(
                    self.detection,
                    self.detection
                )
            )

    def test_bounding_box_outside_frame(self):

        with self.assertRaises(ValidationError):

            self.make_snapshot(
                width=200
            )

    def test_invalid_frame_number(self):

        with self.assertRaises(ValidationError):

            self.make_snapshot(
                frame_number=0
            )

    def test_invalid_frame_dimensions(self):

        with self.assertRaises(ValidationError):

            self.make_snapshot(
                width=0
            )

    def test_immutable_detection(self):

        with self.assertRaises(ValidationError):

            self.detection.confidence = 0.5

    def test_immutable_snapshot(self):

        snapshot = self.make_snapshot()

        with self.assertRaises(ValidationError):

            snapshot.frame_number = 2

    def test_detections_are_tuple(self):

        snapshot = self.make_snapshot(
            detections=[self.detection]
        )

        self.assertIsInstance(
            snapshot.detections,
            tuple
        )

    def test_unknown_field_rejected(self):

        with self.assertRaises(ValidationError):

            self.make_snapshot(
                unknown_field=True
            )


if __name__ == "__main__":

    unittest.main()
