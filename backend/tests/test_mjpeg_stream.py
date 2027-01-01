
import unittest

from unittest.mock import Mock
from uuid import uuid4

from app.services.frame_buffer import FrameBuffer

from app.services.mjpeg_stream import (
    MJPEG_BOUNDARY,
    build_mjpeg_chunk,
    generate_mjpeg_stream
)


class TestMJPEGStream(
    unittest.IsolatedAsyncioTestCase
):

    def setUp(self):

        self.session_id = uuid4()

        self.buffer = FrameBuffer()

        self.buffer.begin_session(
            self.session_id
        )

        self.manager = Mock()

        self.manager.get_stream_snapshot.side_effect = (
            self.buffer.get_snapshot
        )

        self.jpeg_bytes = (
            b"\xff\xd8test-frame\xff\xd9"
        )

    def publish_frame(self, frame_number=1):

        self.buffer.publish(
            session_id=self.session_id,
            frame_number=frame_number,
            jpeg_bytes=self.jpeg_bytes,
            width=960,
            height=540
        )

        return self.buffer.get_snapshot().frame

    def create_stream(self):

        return generate_mjpeg_stream(
            manager=self.manager,
            session_id=self.session_id,
            poll_interval=0
        )

    # --------------------------------------------------
    # Multipart Format
    # --------------------------------------------------

    async def test_mjpeg_boundary(self):

        frame = self.publish_frame()

        chunk = build_mjpeg_chunk(frame)

        self.assertTrue(
            chunk.startswith(
                f"--{MJPEG_BOUNDARY}\r\n".encode()
            )
        )

    async def test_mjpeg_content_type(self):

        frame = self.publish_frame()

        chunk = build_mjpeg_chunk(frame)

        self.assertIn(
            b"Content-Type: image/jpeg\r\n",
            chunk
        )

    async def test_mjpeg_content_length(self):

        frame = self.publish_frame()

        chunk = build_mjpeg_chunk(frame)

        expected = (
            f"Content-Length: "
            f"{len(self.jpeg_bytes)}\r\n"
        ).encode()

        self.assertIn(expected, chunk)

    async def test_mjpeg_binary_payload(self):

        frame = self.publish_frame()

        chunk = build_mjpeg_chunk(frame)

        self.assertTrue(
            chunk.endswith(
                self.jpeg_bytes + b"\r\n"
            )
        )

    async def test_mjpeg_frame_metadata(self):

        frame = self.publish_frame(
            frame_number=10
        )

        chunk = build_mjpeg_chunk(frame)

        self.assertIn(
            b"X-Frame-Number: 10\r\n",
            chunk
        )

        self.assertIn(
            b"X-Frame-Sequence: 1\r\n",
            chunk
        )

    # --------------------------------------------------
    # Streaming Lifecycle
    # --------------------------------------------------

    async def test_completed_session_sends_final_frame(
        self
    ):

        frame = self.publish_frame()

        self.buffer.end_session(
            self.session_id
        )

        chunks = [
            chunk
            async for chunk in self.create_stream()
        ]

        self.assertEqual(len(chunks), 2)

        self.assertEqual(
            chunks[0],
            build_mjpeg_chunk(frame)
        )

        self.assertEqual(
            chunks[1],
            b"--frame--\r\n"
        )

    async def test_completed_session_without_frame(
        self
    ):

        self.buffer.end_session(
            self.session_id
        )

        chunks = [
            chunk
            async for chunk in self.create_stream()
        ]

        self.assertEqual(
            chunks,
            [b"--frame--\r\n"]
        )

    async def test_multiple_frames(self):

        first_frame = self.publish_frame(1)

        stream = self.create_stream()

        try:

            first_chunk = await anext(stream)

            self.assertEqual(
                first_chunk,
                build_mjpeg_chunk(first_frame)
            )

            second_frame = self.publish_frame(2)

            second_chunk = await anext(stream)

            self.assertEqual(
                second_chunk,
                build_mjpeg_chunk(second_frame)
            )

            self.buffer.end_session(
                self.session_id
            )

            self.assertEqual(
                await anext(stream),
                b"--frame--\r\n"
            )

            with self.assertRaises(
                StopAsyncIteration
            ):

                await anext(stream)

        finally:

            await stream.aclose()

    async def test_duplicate_frame_is_not_sent(
        self
    ):

        self.publish_frame()

        stream = self.create_stream()

        try:

            await anext(stream)

            self.buffer.end_session(
                self.session_id
            )

            self.assertEqual(
                await anext(stream),
                b"--frame--\r\n"
            )

        finally:

            await stream.aclose()

    async def test_new_session_closes_old_stream(
        self
    ):

        self.publish_frame()

        stream = self.create_stream()

        try:

            await anext(stream)

            self.buffer.end_session(
                self.session_id
            )

            new_session_id = uuid4()

            self.buffer.begin_session(
                new_session_id
            )

            self.buffer.publish(
                session_id=new_session_id,
                frame_number=1,
                jpeg_bytes=self.jpeg_bytes,
                width=960,
                height=540
            )

            self.assertEqual(
                await anext(stream),
                b"--frame--\r\n"
            )

            with self.assertRaises(
                StopAsyncIteration
            ):

                await anext(stream)

        finally:

            await stream.aclose()

    async def test_cleared_buffer_closes_stream(
        self
    ):

        self.publish_frame()

        stream = self.create_stream()

        try:

            await anext(stream)

            self.buffer.clear()

            self.assertEqual(
                await anext(stream),
                b"--frame--\r\n"
            )

        finally:

            await stream.aclose()


if __name__ == "__main__":

    unittest.main()
