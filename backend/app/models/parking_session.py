
from datetime import datetime
from decimal import Decimal
from uuid import UUID, uuid4

from sqlalchemy import (
    String,
    DateTime,
    Numeric,
    ForeignKey,
    CheckConstraint,
    Index,
    Uuid,
    func,
    text
)

from sqlalchemy.orm import (
    Mapped,
    mapped_column,
    relationship
)

from app.db.base import Base


class ParkingSession(Base):

    __tablename__ = "parking_sessions"

    __table_args__ = (
        CheckConstraint(
            "status IN ('active', 'completed')",
            name="ck_parking_status"
        ),
        CheckConstraint(
            "parking_fee >= 0",
            name="ck_parking_fee"
        ),
        CheckConstraint(
            "exit_at IS NULL OR exit_at >= entry_at",
            name="ck_parking_time"
        ),
        CheckConstraint(
            """
            (
                status = 'active'
                AND exit_at IS NULL
                AND exit_event_id IS NULL
            )
            OR
            (
                status = 'completed'
                AND exit_at IS NOT NULL
                AND exit_event_id IS NOT NULL
            )
            """,
            name="ck_parking_session_state"
        ),
        Index(
            "uq_parking_active_plate",
            "plate_key",
            unique=True,
            postgresql_where=text("status = 'active'")
        ),
        Index(
            "ix_parking_status_entry_at",
            "status",
            "entry_at"
        ),
    )

    id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid4
    )

    entry_event_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "recognition_events.id",
            ondelete="RESTRICT"
        ),
        nullable=False,
        unique=True
    )

    exit_event_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "recognition_events.id",
            ondelete="RESTRICT"
        ),
        nullable=True,
        unique=True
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
        nullable=False,
        index=True
    )

    location: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    entry_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True
    )

    exit_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True
    )

    parking_fee: Mapped[Decimal] = mapped_column(
        Numeric(10, 2),
        nullable=False,
        default=Decimal("0.00"),
        server_default="0.00"
    )

    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="active",
        server_default="active"
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now()
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now()
    )

    entry_event = relationship(
        "RecognitionEventModel",
        foreign_keys=[entry_event_id]
    )

    exit_event = relationship(
        "RecognitionEventModel",
        foreign_keys=[exit_event_id]
    )
