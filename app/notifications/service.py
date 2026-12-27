import logging
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.config import TelegramSettings, get_telegram_settings
from app.db.models import Incident, Notification
from app.notifications.telegram import TelegramDeliveryError, send_message

logger = logging.getLogger(__name__)


def format_alert(incident: Incident, settings: TelegramSettings) -> str:
    camera = (incident.camera_location or "").strip() or (incident.camera_identifier or "").strip()
    detected_at = incident.detected_at.replace(tzinfo=UTC).isoformat(timespec="seconds")
    return (
        f"ResQVision verified incident #{incident.id}\n"
        f"Detected at: {detected_at}\n"
        f"Camera location: {camera}\n"
        f"Confidence: {incident.confidence:.2%}\n"
        f"Dashboard: {settings.dashboard_base_url}/incidents/{incident.id}"
    )


def notify_verified_incident(sessions: sessionmaker[Session], incident_id: int) -> int | None:
    """Deliver at most one alert attempt per verified incident and Telegram chat."""
    try:
        settings = get_telegram_settings()
    except ValueError as error:
        logger.warning("Telegram alerts disabled. %s", error)
        return None
    if settings is None:
        return None

    with sessions.begin() as session:
        # The incident row lock serializes the lookup and claim across processes.
        incident = session.get(Incident, incident_id, with_for_update=True)
        if incident is None or incident.verified_at is None:
            return None

        existing = session.scalar(
            select(Notification.id)
            .where(
                Notification.incident_id == incident_id,
                Notification.recipient_chat_id == settings.chat_id,
            )
            .order_by(Notification.id)
            .limit(1)
        )
        if existing is not None:
            return existing

        message = format_alert(incident, settings)
        notification = Notification(
            incident_id=incident_id,
            recipient_chat_id=settings.chat_id,
            message=message,
        )
        session.add(notification)
        session.flush()
        notification_id = notification.id

    # Commit the claim before calling Telegram. A process interruption leaves a
    # pending row, which suppresses a resend with an uncertain delivery outcome.
    try:
        message_id = send_message(settings, message)
    except TelegramDeliveryError as error:
        with sessions.begin() as session:
            notification = session.get_one(Notification, notification_id)
            notification.status = error.status
            notification.delivery_error = error.code
        logger.warning(
            "Telegram delivery %s for notification %s (%s).",
            error.status,
            notification_id,
            error.code,
        )
    else:
        with sessions.begin() as session:
            notification = session.get_one(Notification, notification_id)
            notification.status = "sent"
            notification.sent_at = datetime.now(UTC).replace(tzinfo=None)
            notification.telegram_message_id = message_id

    return notification_id
