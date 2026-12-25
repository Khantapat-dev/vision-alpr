
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP

from app.core.config import settings

from app.schemas.parking_fee import (
    ParkingFeeResult
)


class ParkingFeeService:

    def __init__(
        self,
        free_minutes: int | None = None,
        hourly_rate: Decimal | None = None
    ):

        self.free_minutes = (
            free_minutes
            if free_minutes is not None
            else settings.parking_free_minutes
        )

        self.hourly_rate = (
            hourly_rate
            if hourly_rate is not None
            else settings.parking_hourly_rate
        )

        if self.free_minutes < 0:

            raise ValueError(
                "Free minutes cannot be negative"
            )

        if (
            not self.hourly_rate.is_finite()
            or self.hourly_rate < 0
        ):

            raise ValueError(
                "Invalid hourly rate"
            )


    @staticmethod
    def validate_datetime(value: datetime):

        if (
            value.tzinfo is None
            or value.utcoffset() is None
        ):

            raise ValueError(
                "Datetime must be timezone-aware"
            )


    def calculate(
        self,
        entry_at: datetime,
        exit_at: datetime
    ) -> ParkingFeeResult:

        self.validate_datetime(entry_at)
        self.validate_datetime(exit_at)

        entry_at = entry_at.astimezone(
            timezone.utc
        )

        exit_at = exit_at.astimezone(
            timezone.utc
        )

        if exit_at < entry_at:

            raise ValueError(
                "Exit time cannot be before entry time"
            )

        duration = exit_at - entry_at

        duration_seconds = (
            Decimal(duration.days * 86400)
            + Decimal(duration.seconds)
            + Decimal(duration.microseconds)
            / Decimal("1000000")
        )

        duration_minutes = (
            duration_seconds / Decimal("60")
        )

        free_seconds = Decimal(
            self.free_minutes * 60
        )

        billable_seconds = max(
            Decimal("0"),
            duration_seconds - free_seconds
        )

        billable_minutes = (
            billable_seconds / Decimal("60")
        )

        billable_hours = int(
            (
                billable_seconds
                / Decimal("3600")
            ).to_integral_value(
                rounding=ROUND_CEILING
            )
        )

        parking_fee = (
            Decimal(billable_hours)
            * self.hourly_rate
        ).quantize(
            Decimal("0.01"),
            rounding=ROUND_HALF_UP
        )

        return ParkingFeeResult(
            entry_at=entry_at,
            exit_at=exit_at,
            duration_seconds=duration_seconds,
            duration_minutes=duration_minutes,
            free_minutes=self.free_minutes,
            billable_minutes=billable_minutes,
            billable_hours=billable_hours,
            hourly_rate=self.hourly_rate,
            parking_fee=parking_fee
        )
