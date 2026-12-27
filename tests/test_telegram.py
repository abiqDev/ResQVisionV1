import json
from unittest.mock import Mock

import pytest

from app.config import TelegramSettings, get_telegram_settings
from app.notifications import telegram

FAKE_TOKEN = "123456:unit-test-token"


def test_settings_read_environment_without_exposing_token(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", FAKE_TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "-1001234567890")
    monkeypatch.setenv("RESQVISION_DASHBOARD_BASE_URL", "https://dashboard.example.test/review/")

    settings = get_telegram_settings()

    assert settings.token == FAKE_TOKEN
    assert settings.chat_id == -1001234567890
    assert settings.dashboard_base_url == "https://dashboard.example.test/review"
    assert FAKE_TOKEN not in repr(settings)


def test_settings_reject_url_with_credentials(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", FAKE_TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "123")
    monkeypatch.setenv("RESQVISION_DASHBOARD_BASE_URL", "https://some-secret@example.test")

    with pytest.raises(ValueError, match="RESQVISION_DASHBOARD_BASE_URL") as error:
        get_telegram_settings()

    assert "some-secret" not in str(error.value)


@pytest.fixture
def telegram_api(monkeypatch):
    connection = Mock()
    constructor = Mock(return_value=connection)
    monkeypatch.setattr(telegram, "HTTPSConnection", constructor)
    return constructor, connection


def test_send_message_posts_to_telegram(telegram_api):
    constructor, connection = telegram_api
    response = connection.getresponse.return_value
    response.status = 200
    response.read.return_value = b'{"ok": true, "result": {"message_id": 71}}'
    settings = TelegramSettings(FAKE_TOKEN, -1001234567890, "https://dashboard.example.test")

    assert telegram.send_message(settings, "Verified incident #1") == 71

    constructor.assert_called_once_with("api.telegram.org", timeout=5)
    assert connection.request.call_args.args == ("POST", f"/bot{FAKE_TOKEN}/sendMessage")
    assert json.loads(connection.request.call_args.kwargs["body"]) == {
        "chat_id": -1001234567890,
        "text": "Verified incident #1",
        "link_preview_options": {"is_disabled": True},
    }
    connection.close.assert_called_once()


@pytest.mark.parametrize(
    ("http_status", "body", "status", "code"),
    [
        (403, b'{"ok": false, "error_code": 403}', "failed", "telegram_rejected_403"),
        (429, b'{"ok": false, "error_code": 429}', "failed", "telegram_rejected_429"),
        (502, b"Bad Gateway", "unknown", "telegram_http_502"),
        (302, b"Redirect", "unknown", "telegram_http_302"),
        (200, b"invalid json", "unknown", "telegram_invalid_response"),
        (200, b'{"ok": true}', "unknown", "telegram_invalid_response"),
    ],
)
def test_send_message_classifies_failure(telegram_api, http_status, body, status, code):
    _, connection = telegram_api
    response = connection.getresponse.return_value
    response.status = http_status
    response.read.return_value = body
    settings = TelegramSettings(FAKE_TOKEN, 123, "https://dashboard.example.test")

    with pytest.raises(telegram.TelegramDeliveryError) as error:
        telegram.send_message(settings, "Verified incident #1")

    assert (error.value.status, error.value.code) == (status, code)
    connection.request.assert_called_once()


def test_send_message_timeout_has_no_retry_or_sensitive_error(telegram_api):
    _, connection = telegram_api
    connection.getresponse.side_effect = TimeoutError(f"debug info: {FAKE_TOKEN}")
    settings = TelegramSettings(FAKE_TOKEN, 123, "https://dashboard.example.test")

    with pytest.raises(telegram.TelegramDeliveryError) as error:
        telegram.send_message(settings, "Verified incident #1")

    assert (error.value.status, str(error.value)) == ("unknown", "telegram_transport_error")
    assert error.value.__suppress_context__
    connection.request.assert_called_once()
