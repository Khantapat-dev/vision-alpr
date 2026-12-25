
from datetime import datetime
from uuid import UUID

from sqlalchemy import (
    String,
    Integer,
    DateTime,
    ForeignKey,
    CheckConstraint,
    Index,
    Uuid,
    func
)

from sqlalchemy.orm import (
    Mapped,
    mapped_column,
    relationship
)

from app.db.base import Base


class RecognitionEventModel(Base):

    __tablename__ = "recognition_events"

    __table_args__ = (
        CheckConstraint(
            "direction IN ('entry', 'exit')",
            name="ck_events_direction"
        ),
        CheckConstraint(
            "track_id >= 0",
            name="ck_events_track_id"
        ),
        CheckConstraint(
            "frame_number >= 1",
            name="ck_events_frame_number"
        ),
        CheckConstraint(
            "plate_votes > 0 AND province_votes > 0",
            name="ck_events_votes"
        ),
        Index(
            "ix_events_plate_detected_at",
            "plate_key",
            "detected_at"
        ),
        Index(
            "ix_events_camera_detected_at",
            "camera_id",
            "detected_at"
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True
    )

    camera_id: Mapped[str] = mapped_column(
        String(100),
        ForeignKey(
            "cameras.id",
            ondelete="RESTRICT"
        ),
        nullable=False
    )

    location: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    direction: Mapped[str] = mapped_column(
        String(10),
        nullable=False
    )

    track_id: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    frame_number: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    plate: Mapped[str] = mapped_column(
        String(20),
        nullable=False
    )

    province: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    plate_key: Mapped[str] = mapped_column(
        String(150),
        nullable=False
    )

    plate_votes: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    province_votes: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    detected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now()
    )

    camera = relationship(
        "Camera",
        back_populates="recognition_events"
    )
