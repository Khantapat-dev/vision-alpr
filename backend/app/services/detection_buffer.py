
from threading import Lock
from uuid import UUID

from app.schemas.detection_metadata import DetectionSnapshot


class DetectionBuffer:

    def __init__(self):

        self._lock = Lock()

        self._session_id: UUID | None = None

        self._active = False

        self._snapshot: DetectionSnapshot | None = None

    def begin_session(
        self,
        session_id: UUID
    ) -> None:

        with self._lock:

            self._session_id = session_id

            self._active = True

            self._snapshot = None

    def publish(
        self,
        snapshot: DetectionSnapshot
    ) -> bool:

        with self._lock:

            if not self._active:

                return False

            if snapshot.session_id != self._session_id:

                return False

            if (
                self._snapshot is not None
                and snapshot.frame_number
                <= self._snapshot.frame_number
            ):

                return False

            self._snapshot = snapshot

            return True

    def get_latest(
        self,
        session_id: UUID | None = None
    ) -> DetectionSnapshot | None:

        with self._lock:

            if (
                session_id is not None
                and session_id != self._session_id
            ):

                return None

            return self._snapshot

    def end_session(
        self,
        session_id: UUID
    ) -> bool:

        with self._lock:

            if session_id != self._session_id:

                return False

            self._active = False

            return True

    def clear(self) -> None:

        with self._lock:

            self._session_id = None

            self._active = False

            self._snapshot = None
