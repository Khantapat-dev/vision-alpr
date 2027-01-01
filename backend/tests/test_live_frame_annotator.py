
import unittest

from types import SimpleNamespace

import numpy as np

from app.schemas.consensus import ConsensusStatus
from app.schemas.overlay import OverlayOptions

from app.services.live_frame_annotator import LiveFrameAnnotator
from app.services.overlay_store import OverlayStore


class TestLiveFrameAnnotator(unittest.TestCase):

    def setUp(self):

        self.frame = np.zeros(
            (540, 960, 3),
            dtype=np.uint8
        )

        self.store = OverlayStore()

        self.annotator = LiveFrameAnnotator(
            overlay_store=self.store
        )

        self.observation = SimpleNamespace(
            track_id=11,
            track=SimpleNamespace(
                bbox=SimpleNamespace(
                    x1=200,
                    y1=200,
                    x2=400,
                    y2=260
                ),
                confidence=0.7
            ),
            consensus=SimpleNamespace(
                status=ConsensusStatus.PENDING
            )
        )

        self.result = SimpleNamespace(
            observations=[self.observation]
        )

    def annotate(self, options=None):

        return self.annotator.annotate(
            frame=self.frame,
            result=self.result,
            options=options
        )

    def test_default_overlay(self):

        annotated = self.annotate()

        self.assertFalse(
            np.array_equal(
                annotated,
                self.frame
            )
        )

    def test_disable_overlay_dynamically(self):

        self.store.update(
            OverlayOptions(enabled=False)
        )

        annotated = self.annotate()

        np.testing.assert_array_equal(
            annotated,
            self.frame
        )

    def test_reenable_overlay_dynamically(self):

        self.store.update(
            OverlayOptions(enabled=False)
        )

        disabled = self.annotate()

        self.store.update(
            OverlayOptions(enabled=True)
        )

        enabled = self.annotate()

        np.testing.assert_array_equal(
            disabled,
            self.frame
        )

        self.assertFalse(
            np.array_equal(
                enabled,
                self.frame
            )
        )

    def test_bounding_box_only(self):

        self.store.update(
            OverlayOptions(
                show_track_id=False,
                show_confidence=False,
                show_status=False
            )
        )

        annotated = self.annotate()

        self.assertEqual(
            tuple(annotated[230, 200]),
            (0, 255, 255)
        )

        self.assertEqual(
            np.count_nonzero(annotated[:190]),
            0
        )

    def test_label_only(self):

        self.store.update(
            OverlayOptions(
                show_bounding_box=False
            )
        )

        annotated = self.annotate()

        self.assertEqual(
            tuple(annotated[230, 200]),
            (0, 0, 0)
        )

        self.assertGreater(
            np.count_nonzero(annotated),
            0
        )

    def test_all_elements_hidden(self):

        self.store.update(
            OverlayOptions(
                show_bounding_box=False,
                show_track_id=False,
                show_confidence=False,
                show_status=False
            )
        )

        np.testing.assert_array_equal(
            self.annotate(),
            self.frame
        )

    def test_reset_overlay(self):

        self.store.update(
            OverlayOptions(enabled=False)
        )

        self.store.reset()

        self.assertFalse(
            np.array_equal(
                self.annotate(),
                self.frame
            )
        )

    def test_explicit_per_frame_override(self):

        annotated = self.annotate(
            options=OverlayOptions(enabled=False)
        )

        np.testing.assert_array_equal(
            annotated,
            self.frame
        )

        self.assertTrue(
            self.store.get().enabled
        )

    def test_original_frame_unchanged(self):

        original = self.frame.copy()

        annotated = self.annotate()

        np.testing.assert_array_equal(
            self.frame,
            original
        )

        self.assertIsNot(
            annotated,
            self.frame
        )

    def test_empty_observations(self):

        result = SimpleNamespace(
            observations=[]
        )

        annotated = self.annotator.annotate(
            frame=self.frame,
            result=result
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
