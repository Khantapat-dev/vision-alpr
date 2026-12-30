
import unittest

from types import SimpleNamespace

import numpy as np

from app.services.frame_annotator import FrameAnnotator
from app.schemas.consensus import ConsensusStatus


class TestFrameAnnotator(unittest.TestCase):

    def setUp(self):

        self.annotator = FrameAnnotator()

        self.frame = np.zeros(
            (480, 640, 3),
            dtype=np.uint8
        )

    def create_result(self, status):

        bbox = SimpleNamespace(
            x1=200,
            y1=200,
            x2=400,
            y2=260
        )

        track = SimpleNamespace(
            bbox=bbox,
            confidence=0.95
        )

        observation = SimpleNamespace(
            track_id=1,
            track=track,
            consensus=SimpleNamespace(
                status=status
            )
        )

        return SimpleNamespace(
            observations=[observation]
        )

    def test_pending_bounding_box(self):

        result = self.create_result(
            ConsensusStatus.PENDING
        )

        annotated = self.annotator.annotate(
            self.frame,
            result
        )

        self.assertEqual(
            tuple(annotated[230, 200]),
            (0, 255, 255)
        )

    def test_partial_bounding_box(self):

        result = self.create_result(
            ConsensusStatus.PARTIAL
        )

        annotated = self.annotator.annotate(
            self.frame,
            result
        )

        self.assertEqual(
            tuple(annotated[230, 200]),
            (0, 165, 255)
        )

    def test_confirmed_bounding_box(self):

        result = self.create_result(
            ConsensusStatus.CONFIRMED
        )

        annotated = self.annotator.annotate(
            self.frame,
            result
        )

        self.assertEqual(
            tuple(annotated[230, 200]),
            (0, 255, 0)
        )

    def test_original_frame_is_unchanged(self):

        original = self.frame.copy()

        result = self.create_result(
            ConsensusStatus.CONFIRMED
        )

        annotated = self.annotator.annotate(
            self.frame,
            result
        )

        np.testing.assert_array_equal(
            self.frame,
            original
        )

        self.assertFalse(
            np.array_equal(
                annotated,
                original
            )
        )

    def test_empty_observations(self):

        result = SimpleNamespace(
            observations=[]
        )

        annotated = self.annotator.annotate(
            self.frame,
            result
        )

        np.testing.assert_array_equal(
            annotated,
            self.frame
        )

        self.assertIsNot(
            annotated,
            self.frame
        )


if __name__ == "__main__":
    unittest.main()
