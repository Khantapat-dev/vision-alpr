
import unittest

from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from app.schemas.consensus import ConsensusStatus
from app.schemas.overlay import OverlayOptions
from app.schemas.recognition_runner import RunnerFrame

from app.services.jpeg_encoder import JPEGEncodingError

from app.services.live_frame_annotator import (
    LiveFrameAnnotator
)

from app.services.recognition_manager import (
    RecognitionManager
)


class TestDetectionIntegration(unittest.TestCase):

    def setUp(self):

        self.manager = RecognitionManager()

        self.session_id = uuid4()

        self.frame = np.zeros(
            (540, 960, 3),
            dtype=np.uint8
        )

        self.begin_session(self.session_id)

    def tearDown(self):

        self.manager.shutdown()

    def begin_session(self, session_id):

        self.manager._stop_event.clear()

        self.manager._jpeg_encoder.reset()

        self.manager._frame_buffer.begin_session(
            session_id
        )

        self.manager._detection_buffer.begin_session(
            session_id
        )

    def make_output(
        self,
        frame_number=1,
        empty=False
    ):

        observation = SimpleNamespace(
            track_id=11,
            track=SimpleNamespace(
                bbox=SimpleNamespace(
                    x1=200,
                    y1=200,
                    x2=400,
                    y2=260
                ),
                confidence=0.7,
                sharpness=850.0
            ),
            consensus=SimpleNamespace(
                status=ConsensusStatus.PENDING
            ),
            ocr_executed=True
        )

        observations = (
            []
            if empty
            else [observation]
        )

        result = SimpleNamespace(
            observations=observations
        )

        annotator = LiveFrameAnnotator(
            overlay_store=self.manager._overlay_store
        )

        annotated_frame = annotator.annotate(
            frame=self.frame,
            result=result
        )

        return RunnerFrame(
            frame_number=frame_number,
            frame=self.frame,
            annotated_frame=annotated_frame,
            recognition=result,
            processing_ms=30.0,
            fps=33.0
        )

    def publish(
        self,
        frame_number=1,
        session_id=None,
        empty=False
    ):

        # Reset limiter for deterministic tests.

        self.manager._jpeg_encoder.reset()

        self.manager._publish_stream_frame(
            output=self.make_output(
                frame_number=frame_number,
                empty=empty
            ),
            session_id=session_id or self.session_id
        )

    def test_initial_detection_snapshot(self):

        self.assertIsNone(
            self.manager.get_detection_snapshot()
        )

    def test_publish_frame_and_detection(self):

        self.publish()

        stream = self.manager.get_stream_snapshot()

        detection = self.manager.get_detection_snapshot(
            self.session_id
        )

        self.assertIsNotNone(stream.frame)

        self.assertIsNotNone(detection)

        self.assertEqual(
            stream.frame.frame_number,
            detection.frame_number
        )

        self.assertEqual(
            detection.total_detections,
            1
        )

    def test_frame_numbers_remain_synchronized(self):

        for frame_number in (1, 5, 10):

            self.publish(frame_number)

            stream = self.manager.get_stream_snapshot()

            detection = (
                self.manager.get_detection_snapshot(
                    self.session_id
                )
            )

            self.assertEqual(
                stream.frame.frame_number,
                frame_number
            )

            self.assertEqual(
                detection.frame_number,
                frame_number
            )

    def test_empty_detection_frame_is_published(self):

        self.publish(empty=True)

        snapshot = self.manager.get_detection_snapshot(
            self.session_id
        )

        self.assertIsNotNone(snapshot)

        self.assertEqual(
            snapshot.total_detections,
            0
        )

        self.assertIsNotNone(
            self.manager.get_stream_snapshot().frame
        )

    def test_skipped_jpeg_does_not_update_detection(self):

        self.publish(1)

        with patch.object(
            self.manager._jpeg_encoder,
            "encode",
            return_value=None
        ):

            self.manager._publish_stream_frame(
                output=self.make_output(2),
                session_id=self.session_id
            )

        snapshot = self.manager.get_detection_snapshot()

        self.assertEqual(
            snapshot.frame_number,
            1
        )

        self.assertEqual(
            self.manager.get_stream_snapshot().frame.frame_number,
            1
        )

    def test_jpeg_failure_preserves_snapshot(self):

        self.publish(1)

        with patch.object(
            self.manager._jpeg_encoder,
            "encode",
            side_effect=JPEGEncodingError(
                "Simulated JPEG failure"
            )
        ):

            with self.assertLogs(
                "app.services.recognition_manager",
                level="ERROR"
            ):

                self.manager._publish_stream_frame(
                    output=self.make_output(2),
                    session_id=self.session_id
                )

        self.assertEqual(
            self.manager.get_detection_snapshot().frame_number,
            1
        )

        self.assertEqual(
            self.manager.get_stream_snapshot().frame.frame_number,
            1
        )

    def test_metadata_failure_preserves_previous_frame(self):

        self.publish(1)

        with patch(
            "app.services.recognition_manager.build_detection_snapshot",
            side_effect=ValueError(
                "Simulated metadata failure"
            )
        ):

            with self.assertLogs(
                "app.services.recognition_manager",
                level="ERROR"
            ):

                self.publish(2)

        self.assertEqual(
            self.manager.get_detection_snapshot().frame_number,
            1
        )

        self.assertEqual(
            self.manager.get_stream_snapshot().frame.frame_number,
            1
        )

    def test_duplicate_frame_is_rejected(self):

        self.publish(5)

        previous = self.manager.get_detection_snapshot()

        self.publish(5)

        self.assertIs(
            self.manager.get_detection_snapshot(),
            previous
        )

    def test_out_of_order_frame_is_rejected(self):

        self.publish(10)

        self.publish(5)

        self.assertEqual(
            self.manager.get_detection_snapshot().frame_number,
            10
        )

        self.assertEqual(
            self.manager.get_stream_snapshot().frame.frame_number,
            10
        )

    def test_wrong_session_is_rejected(self):

        self.publish(
            session_id=uuid4()
        )

        self.assertIsNone(
            self.manager.get_detection_snapshot()
        )

        self.assertIsNone(
            self.manager.get_stream_snapshot().frame
        )

    def test_stop_prevents_new_snapshot(self):

        self.publish(1)

        self.manager._stop_event.set()

        self.publish(2)

        self.assertEqual(
            self.manager.get_detection_snapshot().frame_number,
            1
        )

    def test_completed_session_retains_final_snapshot(self):

        self.publish(10)

        self.manager._frame_buffer.end_session(
            self.session_id
        )

        self.manager._detection_buffer.end_session(
            self.session_id
        )

        self.publish(11)

        self.assertEqual(
            self.manager.get_detection_snapshot().frame_number,
            10
        )

        self.assertEqual(
            self.manager.get_stream_snapshot().frame.frame_number,
            10
        )

        self.assertFalse(
            self.manager.get_stream_snapshot().active
        )

    def test_new_session_clears_previous_data(self):

        self.publish(10)

        new_session_id = uuid4()

        self.begin_session(new_session_id)

        self.assertIsNone(
            self.manager.get_detection_snapshot()
        )

        self.assertIsNone(
            self.manager.get_stream_snapshot().frame
        )

        self.publish(
            frame_number=1,
            session_id=new_session_id
        )

        self.assertIsNone(
            self.manager.get_detection_snapshot(
                self.session_id
            )
        )

        self.assertEqual(
            self.manager.get_detection_snapshot().session_id,
            new_session_id
        )

    def test_overlay_update_changes_annotation(self):

        enabled_output = self.make_output()

        self.manager.update_overlay_options(
            OverlayOptions(enabled=False)
        )

        disabled_output = self.make_output()

        self.assertFalse(
            np.array_equal(
                enabled_output.annotated_frame,
                self.frame
            )
        )

        np.testing.assert_array_equal(
            disabled_output.annotated_frame,
            self.frame
        )

    def test_disabled_overlay_preserves_detection_metadata(self):

        self.manager.update_overlay_options(
            OverlayOptions(enabled=False)
        )

        self.publish()

        snapshot = self.manager.get_detection_snapshot()

        self.assertIsNotNone(snapshot)

        self.assertEqual(
            snapshot.total_detections,
            1
        )

        self.assertEqual(
            snapshot.detections[0].track_id,
            11
        )

    def test_overlay_configuration_survives_new_session(self):

        options = OverlayOptions(
            enabled=False
        )

        self.manager.update_overlay_options(
            options
        )

        self.begin_session(uuid4())

        self.assertEqual(
            self.manager.get_overlay_options(),
            options
        )

    def test_reset_overlay_options(self):

        self.manager.update_overlay_options(
            OverlayOptions(enabled=False)
        )

        self.manager.reset_overlay_options()

        self.assertEqual(
            self.manager.get_overlay_options(),
            OverlayOptions()
        )

    def test_shutdown_clears_both_buffers(self):

        self.publish()

        self.assertTrue(
            self.manager.shutdown()
        )

        self.assertIsNone(
            self.manager.get_detection_snapshot()
        )

        self.assertIsNone(
            self.manager.get_stream_snapshot().frame
        )


if __name__ == "__main__":
    unittest.main()
