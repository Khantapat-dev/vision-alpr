
from uuid import UUID

from sqlalchemy.orm import Session
from sqlalchemy.dialects.postgresql import insert

from app.models import (
    Camera,
    RecognitionEventModel
)

from app.schemas.recognition_event import (
    RecognitionEvent,
    CameraDirection
)


class RecognitionPersistence:

    @staticmethod
    def validate(
        db: Session,
        event: RecognitionEvent
    ) -> None:

        camera = db.get(
            Camera,
            event.camera_id
        )

        if camera is None:
            raise ValueError("Camera not found")

        if not camera.is_active:
            raise ValueError("Camera is inactive")

        if event.direction not in (
            CameraDirection.ENTRY,
            CameraDirection.EXIT
        ):
            raise ValueError("Invalid direction")

        if camera.direction != event.direction.value:
            raise ValueError("Camera direction mismatch")

        if camera.location != event.location:
            raise ValueError("Camera location mismatch")

        if not event.plate.strip():
            raise ValueError("Plate is required")

        if not event.province.strip():
            raise ValueError("Province is required")

        expected_key = (
            f"{event.plate}:{event.province}"
        )

        if event.plate_key != expected_key:
            raise ValueError("Invalid plate key")

        if (
            event.detected_at.tzinfo is None
            or event.detected_at.utcoffset() is None
        ):
            raise ValueError(
                "Detected time must be timezone-aware"
            )

        if event.track_id < 0:
            raise ValueError("Invalid track ID")

        if event.frame_number < 1:
            raise ValueError("Invalid frame number")

        if (
            event.plate_votes < 1
            or event.province_votes < 1
        ):
            raise ValueError("Invalid recognition votes")


    def save(
        self,
        db: Session,
        event: RecognitionEvent
    ) -> bool:

        event_id = UUID(event.event_id)

        if db.get(RecognitionEventModel, event_id):
            return False

        self.validate(db, event)

        statement = (
            insert(RecognitionEventModel)
            .values(
                id=event_id,
                camera_id=event.camera_id,
                location=event.location,
                direction=event.direction.value,
                track_id=event.track_id,
                frame_number=event.frame_number,
                plate=event.plate,
                province=event.province,
                plate_key=event.plate_key,
                plate_votes=event.plate_votes,
                province_votes=event.province_votes,
                detected_at=event.detected_at
            )
            .on_conflict_do_nothing(
                index_elements=["id"]
            )
            .returning(RecognitionEventModel.id)
        )

        inserted_id = db.execute(
            statement
        ).scalar_one_or_none()

        return inserted_id is not None
