
import unittest

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

from app.services.frame_buffer import FrameBuffer


class TestFrameBuffer(unittest.TestCase):

    def setUp(self):

        self.buffer = FrameBuffer()

        self.session_id = uuid4()

        self.jpeg_bytes = b"mock-jpeg-data"

    def publish_frame(
        self,
        frame_number=1,
        session_id=None
    ):

        return self.buffer.publish(
            session_id=(
                session_id or self.session_id
            ),
            frame_number=frame_number,
            jpeg_bytes=self.jpeg_bytes,
            width=960,
            height=540
        )

    # --------------------------------------------------
    # Initial State
    # --------------------------------------------------

    def test_initial_state(self):

        snapshot = self.buffer.get_snapshot()

        self.assertIsNone(snapshot.session_id)

        self.assertFalse(snapshot.active)

        self.assertIsNone(snapshot.frame)

        self.assertIsNone(
            self.buffer.get_latest()
        )

    # --------------------------------------------------
    # Session Lifecycle
    # --------------------------------------------------

    def test_begin_session(self):

        self.buffer.begin_session(
            self.session_id
        )

        snapshot = self.buffer.get_snapshot()

        self.assertEqual(
            snapshot.session_id,
            self.session_id
        )

        self.assertTrue(snapshot.active)

        self.assertIsNone(snapshot.frame)

    def test_end_session_retains_latest_frame(self):

        self.buffer.begin_session(
            self.session_id
        )

        self.publish_frame()

        result = self.buffer.end_session(
            self.session_id
        )

        snapshot = self.buffer.get_snapshot()

        self.assertTrue(result)

        self.assertFalse(snapshot.active)

        self.assertIsNotNone(snapshot.frame)

        self.assertEqual(
            snapshot.frame.frame_number,
            1
        )

    def test_new_session_clears_previous_frame(self):

        self.buffer.begin_session(
            self.session_id
        )

        self.publish_frame()

        new_session_id = uuid4()

        self.buffer.begin_session(
            new_session_id
        )

        snapshot = self.buffer.get_snapshot()

        self.assertEqual(
            snapshot.session_id,
            new_session_id
        )

        self.assertTrue(snapshot.active)

        self.assertIsNone(snapshot.frame)

        self.publish_frame(
            frame_number=1,
            session_id=new_session_id
        )

        self.assertEqual(
            self.buffer.get_latest().sequence,
            1
        )

    def test_old_session_cannot_end_new_session(self):

        self.buffer.begin_session(
            self.session_id
        )

        new_session_id = uuid4()

        self.buffer.begin_session(
            new_session_id
        )

        result = self.buffer.end_session(
            self.session_id
        )

        self.assertFalse(result)

        self.assertTrue(
            self.buffer.get_snapshot().active
        )

    def test_clear(self):

        self.buffer.begin_session(
            self.session_id
        )

        self.publish_frame()

        self.buffer.clear()

        snapshot = self.buffer.get_snapshot()

        self.assertIsNone(snapshot.session_id)

        self.assertFalse(snapshot.active)

        self.assertIsNone(snapshot.frame)

    # --------------------------------------------------
    # Frame Publishing
    # --------------------------------------------------

    def test_publish_frame(self):

        self.buffer.begin_session(
            self.session_id
        )

        result = self.publish_frame()

        frame = self.buffer.get_latest()

        self.assertTrue(result)

        self.assertIsNotNone(frame)

        self.assertEqual(
            frame.session_id,
            self.session_id
        )

        self.assertEqual(frame.sequence, 1)

        self.assertEqual(frame.frame_number, 1)

        self.assertEqual(frame.width, 960)

        self.assertEqual(frame.height, 540)

        self.assertEqual(
            frame.jpeg_bytes,
            self.jpeg_bytes
        )

        self.assertIsNotNone(
            frame.created_at.tzinfo
        )

    def test_latest_frame_replaces_previous_frame(self):

        self.buffer.begin_session(
            self.session_id
        )

        self.publish_frame(frame_number=1)

        self.publish_frame(frame_number=5)

        frame = self.buffer.get_latest()

        self.assertEqual(frame.sequence, 2)

        self.assertEqual(frame.frame_number, 5)

    def test_publish_without_active_session(self):

        result = self.publish_frame()

        self.assertFalse(result)

        self.assertIsNone(
            self.buffer.get_latest()
        )

    def test_publish_after_session_ended(self):

        self.buffer.begin_session(
            self.session_id
        )

        self.publish_frame(frame_number=1)

        self.buffer.end_session(
            self.session_id
        )

        result = self.publish_frame(
            frame_number=2
        )

        self.assertFalse(result)

        self.assertEqual(
            self.buffer.get_latest().frame_number,
            1
        )

    def test_reject_previous_session_frame(self):

        self.buffer.begin_session(
            self.session_id
        )

        new_session_id = uuid4()

        self.buffer.begin_session(
            new_session_id
        )

        result = self.publish_frame(
            frame_number=10,
            session_id=self.session_id
        )

        self.assertFalse(result)

        self.assertIsNone(
            self.buffer.get_latest()
        )

    def test_reject_duplicate_frame(self):

        self.buffer.begin_session(
            self.session_id
        )

        self.publish_frame(frame_number=5)

        result = self.publish_frame(
            frame_number=5
        )

        self.assertFalse(result)

        self.assertEqual(
            self.buffer.get_latest().sequence,
            1
        )

    def test_reject_out_of_order_frame(self):

        self.buffer.begin_session(
            self.session_id
        )

        self.publish_frame(frame_number=10)

        result = self.publish_frame(
            frame_number=5
        )

        self.assertFalse(result)

        self.assertEqual(
            self.buffer.get_latest().frame_number,
            10
        )

    # --------------------------------------------------
    # Validation
    # --------------------------------------------------

    def test_reject_invalid_frame_number(self):

        with self.assertRaises(ValueError):

            self.publish_frame(frame_number=0)

    def test_reject_empty_jpeg_data(self):

        with self.assertRaises(ValueError):

            self.buffer.publish(
                session_id=self.session_id,
                frame_number=1,
                jpeg_bytes=b"",
                width=960,
                height=540
            )

    def test_reject_mutable_jpeg_data(self):

        with self.assertRaises(TypeError):

            self.buffer.publish(
                session_id=self.session_id,
                frame_number=1,
                jpeg_bytes=bytearray(b"data"),
                width=960,
                height=540
            )

    def test_reject_invalid_dimensions(self):

        for width, height in [
            (0, 540),
            (960, 0),
            (-1, 540)
        ]:

            with self.subTest(
                width=width,
                height=height
            ):

                with self.assertRaises(ValueError):

                    self.buffer.publish(
                        session_id=self.session_id,
                        frame_number=1,
                        jpeg_bytes=self.jpeg_bytes,
                        width=width,
                        height=height
                    )

    # --------------------------------------------------
    # Concurrent Access
    # --------------------------------------------------

    def test_concurrent_readers_and_writer(self):

        self.buffer.begin_session(
            self.session_id
        )

        total_frames = 1000

        barrier = Barrier(4)

        def writer():

            barrier.wait(timeout=5)

            for number in range(
                1,
                total_frames + 1
            ):

                self.assertTrue(
                    self.publish_frame(
                        frame_number=number
                    )
                )

        def reader():

            barrier.wait(timeout=5)

            last_sequence = 0

            for _ in range(total_frames):

                snapshot = (
                    self.buffer.get_snapshot()
                )

                self.assertEqual(
                    snapshot.session_id,
                    self.session_id
                )

                self.assertTrue(snapshot.active)

                frame = snapshot.frame

                if frame is None:

                    continue

                self.assertEqual(
                    frame.session_id,
                    snapshot.session_id
                )

                self.assertGreaterEqual(
                    frame.sequence,
                    last_sequence
                )

                self.assertEqual(
                    frame.sequence,
                    frame.frame_number
                )

                self.assertEqual(
                    frame.jpeg_bytes,
                    self.jpeg_bytes
                )

                last_sequence = frame.sequence

        with ThreadPoolExecutor(
            max_workers=4
        ) as executor:

            futures = [
                executor.submit(writer),
                executor.submit(reader),
                executor.submit(reader),
                executor.submit(reader)
            ]

            for future in futures:

                future.result(timeout=10)

        frame = self.buffer.get_latest()

        self.assertEqual(
            frame.frame_number,
            total_frames
        )

        self.assertEqual(
            frame.sequence,
            total_frames
        )


if __name__ == "__main__":

    unittest.main()
