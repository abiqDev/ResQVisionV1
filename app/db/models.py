from datetime import datetime
from decimal import Decimal

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    ForeignKey,
    Index,
    Numeric,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.mysql import DATETIME
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    __table_args__ = (
        UniqueConstraint("username", name="uq_users_username"),
        {"mysql_engine": "InnoDB", "mysql_charset": "utf8mb4"},
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(64))
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(32))


class Incident(Base):
    __tablename__ = "incidents"
    __table_args__ = (
        CheckConstraint(
            "NULLIF(TRIM(camera_identifier), '') IS NOT NULL "
            "OR NULLIF(TRIM(camera_location), '') IS NOT NULL",
            name="ck_incidents_camera_present",
        ),
        CheckConstraint("confidence BETWEEN 0 AND 1", name="ck_incidents_confidence"),
        UniqueConstraint("source_event_key", name="uq_incidents_source_event_key"),
        Index("ix_incidents_detected_at", "detected_at"),
        {"mysql_engine": "InnoDB", "mysql_charset": "utf8mb4"},
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    detected_at: Mapped[datetime] = mapped_column(DATETIME(fsp=6))
    verified_at: Mapped[datetime | None] = mapped_column(DATETIME(fsp=6))
    source_event_key: Mapped[str | None] = mapped_column(String(64))
    camera_identifier: Mapped[str | None] = mapped_column(String(100))
    camera_location: Mapped[str | None] = mapped_column(String(255))
    confidence: Mapped[Decimal] = mapped_column(Numeric(6, 5))
    severity: Mapped[str | None] = mapped_column(String(32))
    evidence_path: Mapped[str | None] = mapped_column(String(512))


class Notification(Base):
    __tablename__ = "notifications"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'sent', 'failed', 'unknown')", name="ck_notifications_status"
        ),
        CheckConstraint(
            "(status = 'sent' AND sent_at IS NOT NULL) "
            "OR (status <> 'sent' AND sent_at IS NULL)",
            name="ck_notifications_sent_at",
        ),
        Index("ix_notifications_incident_id", "incident_id"),
        {"mysql_engine": "InnoDB", "mysql_charset": "utf8mb4"},
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    incident_id: Mapped[int] = mapped_column(
        ForeignKey("incidents.id", name="fk_notifications_incident_id", ondelete="RESTRICT")
    )
    recipient_chat_id: Mapped[int] = mapped_column(BigInteger)
    message: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(
        String(16, collation="utf8mb4_bin"), server_default="pending"
    )
    sent_at: Mapped[datetime | None] = mapped_column(DATETIME(fsp=6))
    telegram_message_id: Mapped[int | None] = mapped_column(BigInteger)
    delivery_error: Mapped[str | None] = mapped_column(String(64))

    incident: Mapped[Incident] = relationship()
