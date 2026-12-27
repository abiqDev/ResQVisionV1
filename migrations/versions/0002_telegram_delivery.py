"""Track incident verification and Telegram delivery outcomes."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import mysql

revision = "0002_telegram_delivery"
down_revision = "0001_initial_mysql_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("incidents", sa.Column("verified_at", mysql.DATETIME(fsp=6)))
    op.execute(
        "ALTER TABLE notifications "
        "ADD COLUMN telegram_message_id BIGINT, "
        "ADD COLUMN delivery_error VARCHAR(64), "
        "DROP CHECK ck_notifications_status, "
        "ADD CONSTRAINT ck_notifications_status "
        "CHECK (status IN ('pending', 'sent', 'failed', 'unknown'))"
    )


def downgrade() -> None:
    op.execute("UPDATE notifications SET status = 'failed' WHERE status = 'unknown'")
    op.execute(
        "ALTER TABLE notifications "
        "DROP COLUMN telegram_message_id, "
        "DROP COLUMN delivery_error, "
        "DROP CHECK ck_notifications_status, "
        "ADD CONSTRAINT ck_notifications_status CHECK (status IN ('pending', 'sent', 'failed'))"
    )
    op.drop_column("incidents", "verified_at")
