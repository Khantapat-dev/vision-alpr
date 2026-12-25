from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from uuid import UUID


class ParkingAction(str, Enum):

    SESSION_CREATED = "session_created"
    SESSION_COMPLETED = "session_completed"

    DUPLICATE_EVENT = "duplicate_event"
    ALREADY_PARKED = "already_parked"

    NO_ACTIVE_SESSION = "no_active_session"
    INVALID_EXIT_TIME = "invalid_exit_time"


@dataclass(frozen=True)
class ParkingProcessResult:

    event_id: UUID

    action: ParkingAction

    session_id: UUID | None = None

    parking_fee: Decimal | None = None

    @property
    def session_changed(self) -> bool:

        return self.action in (
            ParkingAction.SESSION_CREATED,
            ParkingAction.SESSION_COMPLETED
        )