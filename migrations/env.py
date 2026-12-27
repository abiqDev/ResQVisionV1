from logging.config import fileConfig

from alembic import context
from sqlalchemy.engine import Connection

from app.config import get_database_url
from app.db.models import Base
from app.db.session import create_database_engine

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)


def run_online(connection: Connection) -> None:
    context.configure(
        connection=connection, target_metadata=Base.metadata, compare_server_default=True
    )
    with context.begin_transaction():
        context.run_migrations()


existing_connection = config.attributes.get("connection")
if existing_connection is not None:
    run_online(existing_connection)
elif context.is_offline_mode():
    context.configure(dialect_name="mysql", target_metadata=Base.metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    url = get_database_url()
    if url is None:
        raise RuntimeError("Set RESQVISION_DB_USER and the MySQL connection settings before running Alembic.")

    engine = create_database_engine(url)
    try:
        with engine.connect() as connection:
            run_online(connection)
    finally:
        engine.dispose()
