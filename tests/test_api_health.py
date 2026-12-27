from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.config import get_database_url
from app.main import app


def test_database_url_preserves_password_characters(monkeypatch):
    monkeypatch.setenv("RESQVISION_DB_HOST", "db.example")
    monkeypatch.setenv("RESQVISION_DB_PORT", "3308")
    monkeypatch.setenv("RESQVISION_DB_NAME", "resqvision_test")
    monkeypatch.setenv("RESQVISION_DB_USER", "resqvision")
    monkeypatch.setenv("RESQVISION_DB_PASSWORD", "sample@pass:/%#")

    url = get_database_url()

    assert url.drivername == "mysql+pymysql"
    assert (url.host, url.port, url.database) == ("db.example", 3308, "resqvision_test")
    assert url.password == "sample@pass:/%#"
    assert url.query["charset"] == "utf8mb4"


def test_api_starts_without_database_configuration(monkeypatch):
    monkeypatch.delenv("RESQVISION_DB_USER", raising=False)

    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/favicon.ico").status_code == 204
        response = client.get("/health/db")

    assert response.status_code == 503
    assert response.json() == {"detail": "Database is not configured."}


def test_database_health_handles_connection_failure(monkeypatch):
    monkeypatch.setenv("RESQVISION_DB_USER", "resqvision")

    def fail_query(*args, **kwargs):
        raise OperationalError(None, None, RuntimeError("internal database error"))

    monkeypatch.setattr(Session, "execute", fail_query)
    with TestClient(app) as client:
        response = client.get("/health/db")
        assert client.get("/health").status_code == 200

    assert response.status_code == 503
    assert response.json() == {"detail": "Database is unavailable."}
