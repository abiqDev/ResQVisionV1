import json
from contextlib import closing
from http.client import HTTPException, HTTPSConnection
from typing import Literal

from app.config import TelegramSettings


class TelegramDeliveryError(Exception):
    def __init__(self, status: Literal["failed", "unknown"], code: str) -> None:
        super().__init__(code)
        self.status = status
        self.code = code


def send_message(settings: TelegramSettings, message: str) -> int:
    body = json.dumps(
        {
            "chat_id": settings.chat_id,
            "text": message,
            "link_preview_options": {"is_disabled": True},
        }
    ).encode("utf-8")

    try:
        with closing(HTTPSConnection("api.telegram.org", timeout=5)) as connection:
            connection.request(
                "POST",
                f"/bot{settings.token}/sendMessage",
                body=body,
                headers={"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            http_status = response.status
            response_body = response.read(65_536)
    except (OSError, HTTPException):
        raise TelegramDeliveryError("unknown", "telegram_transport_error") from None

    if http_status >= 500 or 300 <= http_status < 400:
        raise TelegramDeliveryError("unknown", f"telegram_http_{http_status}")

    try:
        data = json.loads(response_body)
    except ValueError:
        raise TelegramDeliveryError("unknown", "telegram_invalid_response") from None

    if isinstance(data, dict):
        if data.get("ok") is False:
            error_code = data.get("error_code")
            if type(error_code) is int and 400 <= error_code < 500:
                raise TelegramDeliveryError("failed", f"telegram_rejected_{error_code}")

        result = data.get("result")
        if http_status == 200 and data.get("ok") is True and isinstance(result, dict):
            message_id = result.get("message_id")
            if type(message_id) is int and 0 <= message_id < 2**63:
                return message_id

    raise TelegramDeliveryError("unknown", "telegram_invalid_response")
