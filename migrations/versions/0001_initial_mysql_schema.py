"""Create the users, incidents, and notifications tables."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import mysql

revision = "0001_initial_mysql_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("username", sa.String(64), nullable=False),
        sa.Column("password_hash", sa.String(255), nullable=False),
        sa.Column("role", sa.String(32), nullable=False),
        sa.UniqueConstraint("username", name="uq_users_username"),
        mysql_engine="InnoDB",
        mysql_charset="utf8mb4",
    )
    op.create_table(
        "incidents",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("detected_at", mysql.DATETIME(fsp=6), nullable=False),
        sa.Column("camera_identifier", sa.String(100)),
        sa.Column("camera_location", sa.String(255)),
        sa.Column("confidence", sa.Numeric(6, 5), nullable=False),
        sa.Column("severity", sa.String(32)),
        sa.Column("evidence_path", sa.String(512)),
        sa.CheckConstraint(
            "NULLIF(TRIM(camera_identifier), '') IS NOT NULL "
            "OR NULLIF(TRIM(camera_location), '') IS NOT NULL",
            name="ck_incidents_camera_present",
        ),
        sa.CheckConstraint("confidence BETWEEN 0 AND 1", name="ck_incidents_confidence"),
        mysql_engine="InnoDB",
        mysql_charset="utf8mb4",
    )
    op.create_index("ix_incidents_detected_at", "incidents", ["detected_at"])
    op.create_table(
        "notifications",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("incident_id", sa.Integer(), nullable=False),
        sa.Column("recipient_chat_id", sa.BigInteger(), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column(
            "status", sa.String(16, collation="utf8mb4_bin"), nullable=False, server_default="pending"
        ),
        sa.Column("sent_at", mysql.DATETIME(fsp=6)),
        sa.ForeignKeyConstraint(
            ["incident_id"],
            ["incidents.id"],
            name="fk_notifications_incident_id",
            ondelete="RESTRICT",
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'sent', 'failed')", name="ck_notifications_status"
        ),
        sa.CheckConstraint(
            "(status = 'sent' AND sent_at IS NOT NULL) "
            "OR (status <> 'sent' AND sent_at IS NULL)",
            name="ck_notifications_sent_at",
        ),
        mysql_engine="InnoDB",
        mysql_charset="utf8mb4",
    )
    op.create_index("ix_notifications_incident_id", "notifications", ["incident_id"])


def downgrade() -> None:
    op.drop_table("notifications")
    op.drop_table("incidents")
    op.drop_table("users")
