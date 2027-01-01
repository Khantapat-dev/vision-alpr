
from datetime import datetime, timezone
from threading import Lock
from uuid import UUID

from app.schemas.streaming import (
    StreamingFrame,
    FrameBufferSnapshot
)


class FrameBuffer:

    def __init__(self):

        self._lock = Lock()

        self._session_id: UUID | None = None

        self._active = False

        self._sequence = 0

        self._latest_frame: StreamingFrame | None = None

    # --------------------------------------------------
    # Session Lifecycle
    # --------------------------------------------------

    def begin_session(
        self,
        session_id: UUID
    ) -> None:

        with self._lock:

            self._session_id = session_id

            self._active = True

            self._sequence = 0

            self._latest_frame = None

    def end_session(
        self,
        session_id: UUID
    ) -> bool:

        with self._lock:

            if self._session_id != session_id:

                return False

            self._active = False

            return True

    def clear(self) -> None:

        with self._lock:

            self._session_id = None

            self._active = False

            self._sequence = 0

            self._latest_frame = None

    # --------------------------------------------------
    # Frame Publishing
    # --------------------------------------------------

    def publish(
        self,
        session_id: UUID,
        frame_number: int,
        jpeg_bytes: bytes,
        width: int,
        height: int
    ) -> bool:

        if frame_number < 1:

            raise ValueError(
                "Frame number must be positive"
            )

        if not isinstance(jpeg_bytes, bytes):

            raise TypeError(
                "JPEG data must be bytes"
            )

        if not jpeg_bytes:

            raise ValueError(
                "JPEG data must not be empty"
            )

        if width <= 0 or height <= 0:

            raise ValueError(
                "Frame dimensions must be positive"
            )

        with self._lock:

            # Reject frames from inactive sessions.

            if not self._active:

                return False

            # Reject frames from previous sessions.

            if self._session_id != session_id:

                return False

            # Reject duplicate or out-of-order frames.

            if (
                self._latest_frame is not None
                and frame_number
                <= self._latest_frame.frame_number
            ):

                return False

            self._sequence += 1

            self._latest_frame = StreamingFrame(
                session_id=session_id,
                sequence=self._sequence,
                frame_number=frame_number,
                jpeg_bytes=jpeg_bytes,
                width=width,
                height=height,
                created_at=datetime.now(timezone.utc)
            )

            return True

    # --------------------------------------------------
    # Frame Reading
    # --------------------------------------------------

    def get_latest(
        self
    ) -> StreamingFrame | None:

        with self._lock:

            return self._latest_frame

    def get_snapshot(
        self
    ) -> FrameBufferSnapshot:

        with self._lock:

            return FrameBufferSnapshot(
                session_id=self._session_id,
                active=self._active,
                frame=self._latest_frame
            )
