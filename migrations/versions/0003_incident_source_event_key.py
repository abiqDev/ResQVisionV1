"""Keep repeated processing of a video event linked to the same incident."""

from alembic import op

revision = "0003_incident_source_event_key"
down_revision = "0002_telegram_delivery"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE incidents "
        "ADD COLUMN source_event_key VARCHAR(64), "
        "ADD CONSTRAINT uq_incidents_source_event_key UNIQUE (source_event_key)"
    )


def downgrade() -> None:
    op.execute(
        "ALTER TABLE incidents DROP INDEX uq_incidents_source_event_key, DROP COLUMN source_event_key"
    )
