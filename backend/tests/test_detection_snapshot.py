
import unittest

from types import SimpleNamespace
from uuid import uuid4

import numpy as np

from app.schemas.consensus import ConsensusStatus

from app.schemas.recognition_runner import RunnerFrame

from app.services.detection_snapshot import (
    build_detection_snapshot
)


class TestDetectionSnapshot(unittest.TestCase):

    def setUp(self):

        self.session_id = uuid4()

        self.frame = np.zeros(
            (540, 960, 3),
            dtype=np.uint8
        )

    def make_observation(
        self,
        track_id=1,
        bbox=(100, 100, 300, 200),
        confidence=0.95,
        sharpness=850.0,
        status=None,
        ocr_executed=True
    ):

        x1, y1, x2, y2 = bbox

        consensus = (
            None
            if status is None
            else SimpleNamespace(status=status)
        )

        return SimpleNamespace(
            track_id=track_id,
            track=SimpleNamespace(
                bbox=SimpleNamespace(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2
                ),
                confidence=confidence,
                sharpness=sharpness
            ),
            consensus=consensus,
            ocr_executed=ocr_executed
        )

    def make_output(
        self,
        observations,
        frame_number=1
    ):

        return RunnerFrame(
            frame_number=frame_number,
            frame=self.frame,
            annotated_frame=self.frame.copy(),
            recognition=SimpleNamespace(
                observations=observations
            ),
            processing_ms=30.0,
            fps=33.0
        )

    def build(
        self,
        observations,
        frame_number=1
    ):

        return build_detection_snapshot(
            session_id=self.session_id,
            output=self.make_output(
                observations,
                frame_number
            )
        )

    def test_build_snapshot(self):

        snapshot = self.build(
            [self.make_observation()],
            frame_number=128
        )

        self.assertEqual(
            snapshot.session_id,
            self.session_id
        )

        self.assertEqual(
            snapshot.frame_number,
            128
        )

        self.assertEqual(snapshot.width, 960)
        self.assertEqual(snapshot.height, 540)

        self.assertEqual(
            snapshot.total_detections,
            1
        )

    def test_empty_observations(self):

        snapshot = self.build([])

        self.assertEqual(
            snapshot.detections,
            ()
        )

    def test_pending_without_consensus(self):

        snapshot = self.build(
            [self.make_observation()]
        )

        self.assertEqual(
            snapshot.detections[0].status,
            ConsensusStatus.PENDING
        )

    def test_partial_consensus(self):

        snapshot = self.build([
            self.make_observation(
                status=ConsensusStatus.PARTIAL
            )
        ])

        self.assertEqual(
            snapshot.detections[0].status,
            ConsensusStatus.PARTIAL
        )

    def test_confirmed_consensus(self):

        snapshot = self.build([
            self.make_observation(
                status=ConsensusStatus.CONFIRMED
            )
        ])

        self.assertEqual(
            snapshot.confirmed_detections,
            1
        )

    def test_preserve_detection_metrics(self):

        snapshot = self.build([
            self.make_observation(
                track_id=11,
                confidence=0.7,
                sharpness=458.93,
                ocr_executed=False
            )
        ])

        detection = snapshot.detections[0]

        self.assertEqual(
            detection.track_id,
            11
        )

        self.assertAlmostEqual(
            detection.confidence,
            0.7
        )

        self.assertAlmostEqual(
            detection.sharpness,
            458.93
        )

        self.assertFalse(
            detection.ocr_executed
        )

    def test_clamp_bounding_box(self):

        snapshot = self.build([
            self.make_observation(
                bbox=(-20, -10, 1000, 600)
            )
        ])

        bbox = snapshot.detections[0].bbox

        self.assertEqual(bbox.x1, 0)
        self.assertEqual(bbox.y1, 0)
        self.assertEqual(bbox.x2, 960)
        self.assertEqual(bbox.y2, 540)

    def test_skip_invalid_bounding_box(self):

        snapshot = self.build([
            self.make_observation(
                bbox=(300, 100, 100, 200)
            )
        ])

        self.assertEqual(
            snapshot.total_detections,
            0
        )

    def test_skip_outside_bounding_box(self):

        snapshot = self.build([
            self.make_observation(
                bbox=(1000, 100, 1100, 200)
            )
        ])

        self.assertEqual(
            snapshot.total_detections,
            0
        )

    def test_skip_duplicate_track_ids(self):

        snapshot = self.build([
            self.make_observation(track_id=1),
            self.make_observation(track_id=1),
            self.make_observation(track_id=2)
        ])

        self.assertEqual(
            snapshot.total_detections,
            2
        )

        self.assertEqual(
            [
                detection.track_id
                for detection in snapshot.detections
            ],
            [1, 2]
        )

    def test_multiple_detections(self):

        snapshot = self.build([
            self.make_observation(
                track_id=1
            ),
            self.make_observation(
                track_id=3,
                status=ConsensusStatus.CONFIRMED
            ),
            self.make_observation(
                track_id=6,
                status=ConsensusStatus.PARTIAL
            )
        ])

        self.assertEqual(
            snapshot.total_detections,
            3
        )

        self.assertEqual(
            snapshot.confirmed_detections,
            1
        )

    def test_original_frame_unchanged(self):

        original = self.frame.copy()

        self.build(
            [self.make_observation()]
        )

        np.testing.assert_array_equal(
            self.frame,
            original
        )


if __name__ == "__main__":

    unittest.main()
