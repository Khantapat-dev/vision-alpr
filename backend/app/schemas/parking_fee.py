
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal


@dataclass(frozen=True)
class ParkingFeeResult:

    entry_at: datetime

    exit_at: datetime

    duration_seconds: Decimal

    duration_minutes: Decimal

    free_minutes: int

    billable_minutes: Decimal

    billable_hours: int

    hourly_rate: Decimal

    parking_fee: Decimal

    @property
    def is_free(self) -> bool:

        return self.parking_fee == Decimal("0.00")
