
import asyncio

from typing import AsyncIterator
from uuid import UUID

from app.core.config import settings

from app.schemas.streaming import StreamingFrame

from app.services.recognition_manager import (
    RecognitionManager
)


MJPEG_BOUNDARY = "frame"

MJPEG_MEDIA_TYPE = (
    "multipart/x-mixed-replace; "
    f"boundary={MJPEG_BOUNDARY}"
)


def build_mjpeg_chunk(
    frame: StreamingFrame
) -> bytes:

    header = (
        f"--{MJPEG_BOUNDARY}\r\n"
        "Content-Type: image/jpeg\r\n"
        f"Content-Length: {len(frame.jpeg_bytes)}\r\n"
        f"X-Frame-Number: {frame.frame_number}\r\n"
        f"X-Frame-Sequence: {frame.sequence}\r\n"
        "\r\n"
    ).encode("ascii")

    return (
        header
        + frame.jpeg_bytes
        + b"\r\n"
    )


async def generate_mjpeg_stream(
    manager: RecognitionManager,
    session_id: UUID,
    poll_interval: float = (
        settings.streaming_poll_interval
    )
) -> AsyncIterator[bytes]:

    last_sequence = 0

    while True:

        snapshot = manager.get_stream_snapshot()

        # Do not mix frames from different sessions.

        if snapshot.session_id != session_id:

            break

        frame = snapshot.frame

        # Send only newly published frames.

        if (
            frame is not None
            and frame.sequence > last_sequence
        ):

            last_sequence = frame.sequence

            yield build_mjpeg_chunk(frame)

        # Send the final available frame before
        # closing a completed or stopped stream.

        if not snapshot.active:

            break

        # Non-blocking wait for the next frame.

        await asyncio.sleep(poll_interval)

    yield (
        f"--{MJPEG_BOUNDARY}--\r\n"
    ).encode("ascii")
