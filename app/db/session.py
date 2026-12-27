from collections.abc import Iterator

from fastapi import HTTPException, Request
from sqlalchemy import URL, create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session


def create_database_engine(url: URL) -> Engine:
    return create_engine(
        url,
        pool_pre_ping=True,
        hide_parameters=True,
        connect_args={"connect_timeout": 3},
    )


def get_db_session(request: Request) -> Iterator[Session]:
    session_factory = request.app.state.db_session_factory
    if session_factory is None:
        raise HTTPException(status_code=503, detail="Database is not configured.")

    with session_factory() as session:
        yield session
