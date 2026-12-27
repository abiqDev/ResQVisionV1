from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.config import APP_NAME, get_database_url
from app.db.session import create_database_engine, get_db_session
from app.review.routes import STATIC as REVIEW_STATIC, router as review_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    url = get_database_url()
    engine = create_database_engine(url) if url is not None else None
    app.state.db_session_factory = sessionmaker(engine) if engine is not None else None
    try:
        yield
    finally:
        if engine is not None:
            engine.dispose()

app = FastAPI(
    title=APP_NAME,
    version="0.1.0",
    description="API foundation for the ResQVision road accident detection prototype.",
    lifespan=lifespan,
)

app.include_router(review_router)
app.mount("/review/static", StaticFiles(directory=REVIEW_STATIC), name="review_static")


@app.get("/")
def service_info() -> dict[str, str]:
    return {"name": app.title, "version": app.version}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/db", responses={503: {"description": "Database unavailable"}})
def database_health(session: Annotated[Session, Depends(get_db_session)]) -> dict[str, str]:
    try:
        session.execute(text("SELECT 1"))
    except SQLAlchemyError:
        raise HTTPException(status_code=503, detail="Database is unavailable.") from None
    return {"status": "ok"}


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)
