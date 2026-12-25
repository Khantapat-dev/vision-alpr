
from datetime import datetime

from sqlalchemy import (
    String,
    Boolean,
    DateTime,
    CheckConstraint,
    func
)

from sqlalchemy.orm import (
    Mapped,
    mapped_column,
    relationship
)

from app.db.base import Base


class Camera(Base):

    __tablename__ = "cameras"

    __table_args__ = (
        CheckConstraint(
            "direction IN ('entry', 'exit')",
            name="ck_cameras_direction"
        ),
    )

    id: Mapped[str] = mapped_column(
        String(100),
        primary_key=True
    )

    name: Mapped[str] = mapped_column(
        String(100),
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

    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default="true"
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now()
    )

    recognition_events = relationship(
        "RecognitionEventModel",
        back_populates="camera"
    )
