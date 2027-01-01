
import unittest

from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from app.schemas.detection_metadata import DetectionSnapshot
from app.services.detection_buffer import DetectionBuffer


class TestDetectionBuffer(unittest.TestCase):

    def setUp(self):

        self.buffer = DetectionBuffer()
        self.session_id = uuid4()

    def make_snapshot(
        self,
        frame_number=1,
        session_id=None
    ):

        return DetectionSnapshot(
            session_id=session_id or self.session_id,
            frame_number=frame_number,
            width=960,
            height=540,
            detections=()
        )

    def test_initial_state(self):

        self.assertIsNone(
            self.buffer.get_latest()
        )

    def test_begin_session(self):

        self.buffer.begin_session(self.session_id)

        self.assertIsNone(
            self.buffer.get_latest()
        )

    def test_publish_without_active_session(self):

        self.assertFalse(
            self.buffer.publish(
                self.make_snapshot()
            )
        )

    def test_publish_snapshot(self):

        self.buffer.begin_session(self.session_id)

        snapshot = self.make_snapshot()

        self.assertTrue(
            self.buffer.publish(snapshot)
        )

        self.assertEqual(
            self.buffer.get_latest(),
            snapshot
        )

    def test_replace_latest_snapshot(self):

        self.buffer.begin_session(self.session_id)

        self.buffer.publish(
            self.make_snapshot(1)
        )

        latest = self.make_snapshot(2)

        self.assertTrue(
            self.buffer.publish(latest)
        )

        self.assertEqual(
            self.buffer.get_latest(),
            latest
        )

    def test_reject_duplicate_frame(self):

        self.buffer.begin_session(self.session_id)

        snapshot = self.make_snapshot(5)

        self.assertTrue(
            self.buffer.publish(snapshot)
        )

        self.assertFalse(
            self.buffer.publish(snapshot)
        )

    def test_reject_out_of_order_frame(self):

        self.buffer.begin_session(self.session_id)

        self.buffer.publish(
            self.make_snapshot(10)
        )

        self.assertFalse(
            self.buffer.publish(
                self.make_snapshot(5)
            )
        )

        self.assertEqual(
            self.buffer.get_latest().frame_number,
            10
        )

    def test_reject_wrong_session(self):

        self.buffer.begin_session(self.session_id)

        self.assertFalse(
            self.buffer.publish(
                self.make_snapshot(
                    session_id=uuid4()
                )
            )
        )

    def test_get_matching_session(self):

        self.buffer.begin_session(self.session_id)

        snapshot = self.make_snapshot()

        self.buffer.publish(snapshot)

        self.assertEqual(
            self.buffer.get_latest(self.session_id),
            snapshot
        )

    def test_get_wrong_session(self):

        self.buffer.begin_session(self.session_id)

        self.buffer.publish(
            self.make_snapshot()
        )

        self.assertIsNone(
            self.buffer.get_latest(uuid4())
        )

    def test_end_session_retains_snapshot(self):

        self.buffer.begin_session(self.session_id)

        snapshot = self.make_snapshot()

        self.buffer.publish(snapshot)

        self.assertTrue(
            self.buffer.end_session(self.session_id)
        )

        self.assertEqual(
            self.buffer.get_latest(self.session_id),
            snapshot
        )

    def test_reject_publish_after_completion(self):

        self.buffer.begin_session(self.session_id)

        self.buffer.publish(
            self.make_snapshot(1)
        )

        self.buffer.end_session(self.session_id)

        self.assertFalse(
            self.buffer.publish(
                self.make_snapshot(2)
            )
        )

    def test_wrong_session_cannot_end_active_session(self):

        self.buffer.begin_session(self.session_id)

        self.assertFalse(
            self.buffer.end_session(uuid4())
        )

        self.assertTrue(
            self.buffer.publish(
                self.make_snapshot()
            )
        )

    def test_new_session_clears_previous_snapshot(self):

        self.buffer.begin_session(self.session_id)

        self.buffer.publish(
            self.make_snapshot()
        )

        new_session_id = uuid4()

        self.buffer.begin_session(new_session_id)

        self.assertIsNone(
            self.buffer.get_latest()
        )

        self.assertFalse(
            self.buffer.publish(
                self.make_snapshot(2)
            )
        )

        self.assertTrue(
            self.buffer.publish(
                self.make_snapshot(
                    frame_number=1,
                    session_id=new_session_id
                )
            )
        )

    def test_clear(self):

        self.buffer.begin_session(self.session_id)

        self.buffer.publish(
            self.make_snapshot()
        )

        self.buffer.clear()

        self.assertIsNone(
            self.buffer.get_latest()
        )

        self.assertFalse(
            self.buffer.publish(
                self.make_snapshot(2)
            )
        )

    def test_concurrent_readers_and_writer(self):

        self.buffer.begin_session(self.session_id)

        def writer():

            for frame_number in range(1, 101):

                self.assertTrue(
                    self.buffer.publish(
                        self.make_snapshot(frame_number)
                    )
                )

        def reader():

            previous_frame = 0

            for _ in range(200):

                snapshot = self.buffer.get_latest(
                    self.session_id
                )

                if snapshot is None:
                    continue

                self.assertEqual(
                    snapshot.session_id,
                    self.session_id
                )

                self.assertGreaterEqual(
                    snapshot.frame_number,
                    previous_frame
                )

                previous_frame = snapshot.frame_number

        with ThreadPoolExecutor(max_workers=5) as executor:

            futures = [
                executor.submit(writer)
            ]

            futures.extend(
                executor.submit(reader)
                for _ in range(4)
            )

            for future in futures:
                future.result()

        self.assertEqual(
            self.buffer.get_latest().frame_number,
            100
        )


if __name__ == "__main__":
    unittest.main()
