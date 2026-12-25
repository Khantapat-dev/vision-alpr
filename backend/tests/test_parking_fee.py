
import unittest

from datetime import (
    datetime,
    timezone,
    timedelta
)

from decimal import Decimal

from app.services.parking_fee_service import (
    ParkingFeeService
)


class TestParkingFee(unittest.TestCase):

    def setUp(self):

        self.service = ParkingFeeService(
            free_minutes=120,
            hourly_rate=Decimal("20.00")
        )

        self.entry_at = datetime(
            2026, 12, 25,
            9, 0, 0,
            tzinfo=timezone.utc
        )


    def calculate(self, **kwargs):

        return self.service.calculate(
            entry_at=self.entry_at,
            exit_at=(
                self.entry_at
                + timedelta(**kwargs)
            )
        )


    def test_zero_duration(self):

        result = self.calculate(seconds=0)

        self.assertTrue(result.is_free)


    def test_under_free_period(self):

        result = self.calculate(minutes=90)

        self.assertEqual(
            result.parking_fee,
            Decimal("0.00")
        )


    def test_exact_free_period(self):

        result = self.calculate(hours=2)

        self.assertTrue(result.is_free)

        self.assertEqual(
            result.billable_hours, 0
        )


    def test_one_second_over_free_period(self):

        result = self.calculate(
            hours=2,
            seconds=1
        )

        self.assertEqual(
            result.parking_fee,
            Decimal("20.00")
        )


    def test_partial_hour(self):

        result = self.calculate(
            hours=2,
            minutes=30
        )

        self.assertEqual(
            result.billable_hours, 1
        )

        self.assertEqual(
            result.parking_fee,
            Decimal("20.00")
        )


    def test_exact_billable_hour(self):

        result = self.calculate(hours=3)

        self.assertEqual(
            result.parking_fee,
            Decimal("20.00")
        )


    def test_next_billable_hour(self):

        result = self.calculate(
            hours=3,
            seconds=1
        )

        self.assertEqual(
            result.billable_hours, 2
        )

        self.assertEqual(
            result.parking_fee,
            Decimal("40.00")
        )


    def test_multiple_hours(self):

        result = self.calculate(hours=5)

        self.assertEqual(
            result.parking_fee,
            Decimal("60.00")
        )


    def test_overnight_parking(self):

        result = self.calculate(hours=24)

        self.assertEqual(
            result.billable_hours, 22
        )

        self.assertEqual(
            result.parking_fee,
            Decimal("440.00")
        )


    def test_exit_before_entry(self):

        with self.assertRaises(ValueError):

            self.calculate(minutes=-1)


    def test_naive_datetime(self):

        with self.assertRaises(ValueError):

            self.service.calculate(
                entry_at=datetime.now(),
                exit_at=datetime.now()
            )


    def test_different_timezones(self):

        bangkok = timezone(
            timedelta(hours=7)
        )

        exit_at = (
            self.entry_at
            + timedelta(hours=3)
        ).astimezone(bangkok)

        result = self.service.calculate(
            entry_at=self.entry_at,
            exit_at=exit_at
        )

        self.assertEqual(
            result.parking_fee,
            Decimal("20.00")
        )


    def test_custom_rate(self):

        service = ParkingFeeService(
            free_minutes=60,
            hourly_rate=Decimal("35.50")
        )

        result = service.calculate(
            entry_at=self.entry_at,
            exit_at=(
                self.entry_at
                + timedelta(hours=3)
            )
        )

        self.assertEqual(
            result.parking_fee,
            Decimal("71.00")
        )


    def test_zero_free_minutes(self):

        service = ParkingFeeService(
            free_minutes=0,
            hourly_rate=Decimal("20.00")
        )

        result = service.calculate(
            entry_at=self.entry_at,
            exit_at=(
                self.entry_at
                + timedelta(seconds=1)
            )
        )

        self.assertEqual(
            result.parking_fee,
            Decimal("20.00")
        )


    def test_negative_free_minutes(self):

        with self.assertRaises(ValueError):

            ParkingFeeService(
                free_minutes=-1
            )


    def test_negative_hourly_rate(self):

        with self.assertRaises(ValueError):

            ParkingFeeService(
                hourly_rate=Decimal("-20.00")
            )


if __name__ == "__main__":
    unittest.main()
