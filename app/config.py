import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv
from sqlalchemy import URL

load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)

APP_NAME = os.getenv("RESQVISION_APP_NAME", "").strip() or "ResQVision"


@dataclass(frozen=True)
class TelegramSettings:
    token: str = field(repr=False)
    chat_id: int
    dashboard_base_url: str


def get_telegram_settings() -> TelegramSettings | None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id_text = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token and not chat_id_text:
        return None
    if not re.fullmatch(r"[0-9]+:[A-Za-z0-9_-]+", token):
        raise ValueError("Set TELEGRAM_BOT_TOKEN to a valid BotFather token.")

    try:
        chat_id = int(chat_id_text)
    except ValueError:
        raise ValueError("TELEGRAM_CHAT_ID must be a signed numeric chat ID.") from None
    if chat_id == 0 or not -(2**63) <= chat_id < 2**63:
        raise ValueError("TELEGRAM_CHAT_ID must be a nonzero signed 64-bit integer.")

    dashboard = os.getenv("RESQVISION_DASHBOARD_BASE_URL", "").strip().rstrip("/")
    url_error = "Set RESQVISION_DASHBOARD_BASE_URL to an HTTP(S) URL without credentials, query, or fragment."
    try:
        parts = urlsplit(dashboard)
        port = parts.port
    except ValueError:
        raise ValueError(url_error) from None
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.username is not None
        or port == 0
        or "?" in dashboard
        or "#" in dashboard
        or any(character.isspace() for character in dashboard)
        or len(dashboard) > 2048
    ):
        raise ValueError(url_error)

    return TelegramSettings(token, chat_id, dashboard)


def get_database_url() -> URL | None:
    username = os.getenv("RESQVISION_DB_USER", "").strip()
    if not username:
        return None

    port = int(os.getenv("RESQVISION_DB_PORT", "3306"))
    if not 1 <= port <= 65535:
        raise ValueError("RESQVISION_DB_PORT must be between 1 and 65535.")

    return URL.create(
        "mysql+pymysql",
        username=username,
        password=os.getenv("RESQVISION_DB_PASSWORD", ""),
        host=os.getenv("RESQVISION_DB_HOST", "127.0.0.1"),
        port=port,
        database=os.getenv("RESQVISION_DB_NAME", "resqvision"),
        query={"charset": "utf8mb4"},
    )
