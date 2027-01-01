
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID


@dataclass(frozen=True, slots=True)
class EncodedFrame:

    jpeg_bytes: bytes

    width: int

    height: int


@dataclass(frozen=True, slots=True)
class StreamingFrame:

    session_id: UUID

    sequence: int

    frame_number: int

    jpeg_bytes: bytes

    width: int

    height: int

    created_at: datetime


@dataclass(frozen=True, slots=True)
class FrameBufferSnapshot:

    session_id: UUID | None

    active: bool

    frame: StreamingFrame | None
