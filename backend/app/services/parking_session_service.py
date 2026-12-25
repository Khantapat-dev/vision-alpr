
from decimal import Decimal
from uuid import UUID

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.db.session import SessionLocal

from app.models import ParkingSession

from app.schemas.recognition_event import (
    RecognitionEvent,
    CameraDirection
)

from app.schemas.parking_result import (
    ParkingAction,
    ParkingProcessResult
)

from app.services.parking_fee_service import (
    ParkingFeeService
)

from app.services.recognition_persistence import (
    RecognitionPersistence
)


class ParkingSessionService:

    def __init__(
        self,
        fee_service: ParkingFeeService | None = None
    ):

        self.fee_service = (
            fee_service or ParkingFeeService()
        )

        self.persistence = RecognitionPersistence()


    @staticmethod
    def lock_plate(
        db: Session,
        plate_key: str
    ) -> None:

        db.execute(
            text(
                """
                SELECT pg_advisory_xact_lock(
                    hashtextextended(:plate_key, 0)
                )
                """
            ),
            {"plate_key": plate_key}
        )


    @staticmethod
    def find_active_session(
        db: Session,
        plate_key: str
    ) -> ParkingSession | None:

        statement = (
            select(ParkingSession)
            .where(
                ParkingSession.plate_key == plate_key,
                ParkingSession.status == "active"
            )
            .with_for_update()
        )

        return db.scalars(
            statement
        ).one_or_none()


    def handle_entry(
        self,
        db: Session,
        event: RecognitionEvent,
        active_session: ParkingSession | None
    ) -> ParkingProcessResult:

        event_id = UUID(event.event_id)

        if active_session is not None:

            return ParkingProcessResult(
                event_id=event_id,
                action=ParkingAction.ALREADY_PARKED,
                session_id=active_session.id
            )

        parking = ParkingSession(
            entry_event_id=event_id,
            plate=event.plate,
            province=event.province,
            plate_key=event.plate_key,
            location=event.location,
            entry_at=event.detected_at,
            status="active",
            parking_fee=Decimal("0.00")
        )

        db.add(parking)
        db.flush()

        return ParkingProcessResult(
            event_id=event_id,
            action=ParkingAction.SESSION_CREATED,
            session_id=parking.id,
            parking_fee=parking.parking_fee
        )


    def handle_exit(
        self,
        db: Session,
        event: RecognitionEvent,
        active_session: ParkingSession | None
    ) -> ParkingProcessResult:

        event_id = UUID(event.event_id)

        if active_session is None:

            return ParkingProcessResult(
                event_id=event_id,
                action=ParkingAction.NO_ACTIVE_SESSION
            )

        if event.detected_at < active_session.entry_at:

            return ParkingProcessResult(
                event_id=event_id,
                action=ParkingAction.INVALID_EXIT_TIME,
                session_id=active_session.id
            )

        fee = self.fee_service.calculate(
            entry_at=active_session.entry_at,
            exit_at=event.detected_at
        )

        active_session.exit_event_id = event_id

        active_session.exit_at = event.detected_at

        active_session.parking_fee = fee.parking_fee

        active_session.status = "completed"

        db.flush()

        return ParkingProcessResult(
            event_id=event_id,
            action=ParkingAction.SESSION_COMPLETED,
            session_id=active_session.id,
            parking_fee=fee.parking_fee
        )


    def process(
        self,
        db: Session,
        event: RecognitionEvent
    ) -> ParkingProcessResult:

        self.lock_plate(
            db,
            event.plate_key
        )

        inserted = self.persistence.save(
            db,
            event
        )

        if not inserted:

            return ParkingProcessResult(
                event_id=UUID(event.event_id),
                action=ParkingAction.DUPLICATE_EVENT
            )

        active_session = self.find_active_session(
            db,
            event.plate_key
        )

        if event.direction == CameraDirection.ENTRY:

            return self.handle_entry(
                db,
                event,
                active_session
            )

        return self.handle_exit(
            db,
            event,
            active_session
        )


    def process_event(
        self,
        event: RecognitionEvent
    ) -> ParkingProcessResult:

        with SessionLocal.begin() as db:

            result = self.process(
                db,
                event
            )

        return result
