from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import Incident
from app.notifications.service import notify_verified_incident


def record_verified_incident(
    sessions: sessionmaker[Session],
    incident: Incident,
    *,
    verified_at: datetime,
    send_alert: bool = True,
) -> int:
    """Save a verified event and optionally trigger its Telegram alert."""
    if verified_at.utcoffset() is None:
        raise ValueError("The verification timestamp must include a timezone.")
    incident.verified_at = verified_at.astimezone(UTC).replace(tzinfo=None)
    if incident.detected_at.utcoffset() is not None:
        incident.detected_at = incident.detected_at.astimezone(UTC).replace(tzinfo=None)

    event_key = incident.source_event_key
    try:
        with sessions.begin() as session:
            session.add(incident)
            session.flush()
            incident_id = incident.id
    except IntegrityError as error:
        if event_key is None or error.orig.args[0] != 1062:
            raise
        with sessions() as session:
            incident_id = session.scalar(select(Incident.id).where(Incident.source_event_key == event_key))
        if incident_id is None:
            raise

    if send_alert:
        notify_verified_incident(sessions, incident_id)
    return incident_id
