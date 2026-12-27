import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import Mock

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import inspect, select
from sqlalchemy.engine import make_url
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import Incident, Notification, User
from app.db.session import create_database_engine
from app.incidents.service import record_verified_incident
from app.main import app
from app.notifications import service
from app.notifications.telegram import TelegramDeliveryError

ALEMBIC_INI = Path(__file__).resolve().parents[1] / "alembic.ini"
DETECTED_AT = datetime(2026, 12, 17, 4, 5, 6, 123456)
VERIFIED_AT = DETECTED_AT.replace(tzinfo=UTC) + timedelta(seconds=1)


def migration_config(connection):
    config = Config(str(ALEMBIC_INI))
    config.attributes["connection"] = connection
    return config


@pytest.fixture(scope="module")
def mysql_engine():
    value = os.getenv("RESQVISION_TEST_DATABASE_URL")
    if not value:
        pytest.skip("Set RESQVISION_TEST_DATABASE_URL to an empty MySQL test database.")

    url = make_url(value)
    if url.drivername != "mysql+pymysql" or not (url.database or "").endswith("_test"):
        pytest.fail("The MySQL test database must use mysql+pymysql and end in _test.")

    engine = create_database_engine(url)
    try:
        if inspect(engine).get_table_names():
            pytest.fail("The MySQL test database must be empty before running migrations.")

        with engine.begin() as connection:
            command.upgrade(migration_config(connection), "head")
        try:
            with engine.begin() as connection:
                command.downgrade(migration_config(connection), "base")
                assert set(inspect(connection).get_table_names()) == {"alembic_version"}
            with engine.begin() as connection:
                command.upgrade(migration_config(connection), "head")
            yield engine
        finally:
            with engine.begin() as connection:
                command.downgrade(migration_config(connection), "base")
                assert set(inspect(connection).get_table_names()) == {"alembic_version"}
                connection.exec_driver_sql("DROP TABLE alembic_version")
    finally:
        engine.dispose()


@pytest.fixture
def session(mysql_engine):
    with Session(mysql_engine) as db_session:
        yield db_session


def make_incident(**overrides):
    fields = {
        "detected_at": DETECTED_AT,
        "camera_identifier": "UUM-01",
        "confidence": Decimal("0.91527"),
    }
    fields.update(overrides)
    return Incident(**fields)


def test_migrations_match_models(mysql_engine):
    with mysql_engine.begin() as connection:
        config = migration_config(connection)
        assert set(inspect(connection).get_table_names()) == {
            "alembic_version",
            "users",
            "incidents",
            "notifications",
        }
        command.current(config, check_heads=True)
        command.check(config)


def test_committed_records_round_trip(mysql_engine):
    with Session(mysql_engine, expire_on_commit=False) as writer:
        user = User(username="operator", password_hash="test-hash", role="road_monitor")
        incident = make_incident(
            camera_identifier=None,
            camera_location="Pintu Utama 🚦",
            severity="moderate",
            evidence_path="incidents/test.mp4",
        )
        notification = Notification(
            incident=incident, recipient_chat_id=-1001234567890, message="Incident verified"
        )
        writer.add_all([user, notification])
        writer.commit()

    with Session(mysql_engine) as reader:
        stored_user = reader.get(User, user.id)
        stored_notification = reader.get(Notification, notification.id)
        assert stored_user.username == "operator"
        assert stored_user.password_hash == "test-hash"
        assert stored_user.role == "road_monitor"
        assert stored_notification.recipient_chat_id == -1001234567890
        assert stored_notification.status == "pending"
        assert stored_notification.message == "Incident verified"
        stored_incident = stored_notification.incident
        assert stored_incident.detected_at == DETECTED_AT
        assert stored_incident.confidence == Decimal("0.91527")
        assert stored_incident.camera_location == "Pintu Utama 🚦"
        assert stored_incident.severity == "moderate"
        assert stored_incident.evidence_path == "incidents/test.mp4"

        stored_notification.status = "sent"
        stored_notification.sent_at = DETECTED_AT
        reader.commit()

    with Session(mysql_engine) as reader:
        stored_notification = reader.get(Notification, notification.id)
        assert stored_notification.status == "sent"
        assert stored_notification.sent_at == DETECTED_AT
        reader.delete(stored_notification)
        reader.flush()
        reader.delete(reader.get(Incident, incident.id))
        reader.delete(reader.get(User, user.id))
        reader.commit()


def test_username_must_be_unique(session):
    session.add_all([
        User(username="duplicate", password_hash="first-hash", role="road_monitor"),
        User(username="duplicate", password_hash="second-hash", role="road_monitor"),
    ])
    with pytest.raises(IntegrityError, match="uq_users_username"):
        session.flush()


@pytest.mark.parametrize(
    ("fields", "constraint"),
    [
        ({"confidence": Decimal("1.001")}, "ck_incidents_confidence"),
        ({"confidence": Decimal("-0.001")}, "ck_incidents_confidence"),
        ({"camera_identifier": "   "}, "ck_incidents_camera_present"),
    ],
)
def test_invalid_incident_is_rejected(session, fields, constraint):
    session.add(make_incident(**fields))
    with pytest.raises(DBAPIError, match=constraint) as error:
        session.flush()
    assert error.value.orig.args[0] == 3819  # MySQL CHECK constraint violation.


def test_notification_requires_existing_incident(session):
    session.add(Notification(incident_id=2_000_000_000, recipient_chat_id=123, message="Alert"))
    with pytest.raises(IntegrityError) as error:
        session.flush()
    assert error.value.orig.args[0] in (1216, 1452)  # Referenced parent is missing.


def test_incident_with_notification_cannot_be_deleted(session):
    incident = make_incident()
    session.add(Notification(incident=incident, recipient_chat_id=123, message="Alert"))
    session.flush()

    session.delete(incident)
    with pytest.raises(IntegrityError) as error:
        session.flush()
    assert error.value.orig.args[0] in (1217, 1451)  # The parent is still referenced.


@pytest.mark.parametrize(
    ("status", "sent_at", "constraint"),
    [
        ("invalid", None, "ck_notifications_status"),
        ("sent", None, "ck_notifications_sent_at"),
        ("pending", DETECTED_AT, "ck_notifications_sent_at"),
    ],
)
def test_invalid_notification_status_or_timestamp_is_rejected(session, status, sent_at, constraint):
    session.add(
        Notification(
            incident=make_incident(),
            recipient_chat_id=123,
            message="Alert",
            status=status,
            sent_at=sent_at,
        )
    )
    with pytest.raises(DBAPIError, match=constraint) as error:
        session.flush()
    assert error.value.orig.args[0] == 3819


def test_database_health_connects_to_mysql(mysql_engine, monkeypatch):
    url = mysql_engine.url
    monkeypatch.setenv("RESQVISION_DB_HOST", url.host)
    monkeypatch.setenv("RESQVISION_DB_PORT", str(url.port or 3306))
    monkeypatch.setenv("RESQVISION_DB_NAME", url.database)
    monkeypatch.setenv("RESQVISION_DB_USER", url.username)
    monkeypatch.setenv("RESQVISION_DB_PASSWORD", url.password or "")

    with TestClient(app) as client:
        response = client.get("/health/db")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.fixture
def telegram_settings(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456:integration-test-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "-1001234567890")
    monkeypatch.setenv("RESQVISION_DASHBOARD_BASE_URL", "https://dashboard.example.test")


def test_unverified_incident_cannot_send_alert(mysql_engine, telegram_settings, monkeypatch):
    sender = Mock()
    monkeypatch.setattr(service, "send_message", sender)
    sessions = sessionmaker(mysql_engine)
    with sessions.begin() as db:
        incident = make_incident()
        db.add(incident)
        db.flush()
        incident_id = incident.id

    assert service.notify_verified_incident(sessions, incident_id) is None
    sender.assert_not_called()
    with sessions() as db:
        assert db.scalar(select(Notification).where(Notification.incident_id == incident_id)) is None


def test_verification_records_incident_then_sends_complete_alert(
    mysql_engine, telegram_settings, monkeypatch
):
    sessions = sessionmaker(mysql_engine)

    def send_after_commit(settings, message):
        with sessions() as db:
            notification = db.scalar(select(Notification).where(Notification.message == message))
            assert notification.status == "pending"
            assert notification.incident.verified_at == VERIFIED_AT.replace(tzinfo=None)
        return 71

    sender = Mock(side_effect=send_after_commit)
    monkeypatch.setattr(service, "send_message", sender)
    incident_id = record_verified_incident(
        sessions, make_incident(camera_location="UUM Main Gate"), verified_at=VERIFIED_AT
    )

    with sessions() as db:
        notification = db.scalar(select(Notification).where(Notification.incident_id == incident_id))
        assert notification.status == "sent"
        assert notification.sent_at is not None
        assert notification.telegram_message_id == 71
        assert notification.recipient_chat_id == -1001234567890
        assert notification.message.splitlines() == [
            f"ResQVision verified incident #{incident_id}",
            "Detected at: 2026-12-17T04:05:06+00:00",
            "Camera location: UUM Main Gate",
            "Confidence: 91.53%",
            f"Dashboard: https://dashboard.example.test/incidents/{incident_id}",
        ]
        notification_id = notification.id

    assert service.notify_verified_incident(sessions, incident_id) == notification_id
    sender.assert_called_once()


@pytest.mark.parametrize(
    ("status", "code"),
    [("failed", "telegram_rejected_403"), ("unknown", "telegram_transport_error")],
)
def test_failed_or_unconfirmed_delivery_is_recorded_without_resend(
    mysql_engine, telegram_settings, monkeypatch, status, code
):
    sender = Mock(side_effect=TelegramDeliveryError(status, code))
    monkeypatch.setattr(service, "send_message", sender)
    sessions = sessionmaker(mysql_engine)
    incident_id = record_verified_incident(sessions, make_incident(), verified_at=VERIFIED_AT)

    with sessions() as db:
        notification = db.scalar(select(Notification).where(Notification.incident_id == incident_id))
        assert notification.status == status
        assert notification.delivery_error == code
        assert notification.sent_at is None
        assert notification.telegram_message_id is None
        assert notification.incident.camera_identifier == "UUM-01"
        notification_id = notification.id

    assert service.notify_verified_incident(sessions, incident_id) == notification_id
    sender.assert_called_once()


def test_concurrent_calls_submit_one_alert(mysql_engine, telegram_settings, monkeypatch):
    sessions = sessionmaker(mysql_engine)
    with sessions.begin() as db:
        incident = make_incident(verified_at=VERIFIED_AT.replace(tzinfo=None))
        db.add(incident)
        db.flush()
        incident_id = incident.id

    delivery_started = Event()
    release_delivery = Event()
    callers_ready = Barrier(2)

    def send_once(settings, message):
        delivery_started.set()
        assert release_delivery.wait(timeout=5)
        return 72

    sender = Mock(side_effect=send_once)
    monkeypatch.setattr(service, "send_message", sender)

    def submit_alert():
        callers_ready.wait(timeout=5)
        return service.notify_verified_incident(sessions, incident_id)

    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = [pool.submit(submit_alert), pool.submit(submit_alert)]
        try:
            assert delivery_started.wait(timeout=5)
            completed, _ = wait(calls, timeout=4, return_when=FIRST_COMPLETED)
            assert len(completed) == 1
            notification_id = completed.pop().result()
        finally:
            release_delivery.set()
        assert [call.result(timeout=5) for call in calls] == [notification_id, notification_id]

    sender.assert_called_once()
    with sessions() as db:
        notifications = db.scalars(
            select(Notification).where(Notification.incident_id == incident_id)
        ).all()
        assert [(row.id, row.status) for row in notifications] == [(notification_id, "sent")]


def test_reprocessing_video_event_reuses_incident_without_sending(mysql_engine, monkeypatch):
    notify = Mock()
    monkeypatch.setattr("app.incidents.service.notify_verified_incident", notify)
    sessions = sessionmaker(mysql_engine)
    event_key = "b" * 64

    first = record_verified_incident(
        sessions, make_incident(source_event_key=event_key), verified_at=VERIFIED_AT, send_alert=False
    )
    second = record_verified_incident(
        sessions, make_incident(source_event_key=event_key), verified_at=VERIFIED_AT, send_alert=False
    )

    assert first == second
    notify.assert_not_called()
    with sessions() as db:
        matching = db.scalars(select(Incident.id).where(Incident.source_event_key == event_key)).all()
        assert matching == [first]
