
from threading import Lock

from app.schemas.overlay import OverlayOptions


class OverlayStore:

    def __init__(
        self,
        options: OverlayOptions | None = None
    ):

        self._lock = Lock()

        self._options = (
            options
            if options is not None
            else OverlayOptions()
        )

    def get(self) -> OverlayOptions:

        with self._lock:

            return self._options

    def update(
        self,
        options: OverlayOptions
    ) -> OverlayOptions:

        with self._lock:

            self._options = options

            return self._options

    def reset(self) -> OverlayOptions:

        return self.update(
            OverlayOptions()
        )
