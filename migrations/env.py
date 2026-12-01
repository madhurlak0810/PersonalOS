"""Alembic environment.

Runs migrations against the application's configured database rather than a
URL duplicated in alembic.ini, and targets the same declarative metadata the
ORM models use so `alembic revision --autogenerate` has something to diff
against.
"""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from personalos.config import settings
from personalos.persistence.models import Base

config = context.config
if config.config_file_name is not None:
    # `disable_existing_loggers` defaults to True, which silences every logger
    # that already exists -- i.e. every `personalos.*` module logger -- for the
    # rest of the process. Harmless for the `alembic` CLI, which exits; not for
    # a process that runs migrations and then keeps working (app startup, the
    # test suite).
    fileConfig(config.config_file_name, disable_existing_loggers=False)

# `%` is ConfigParser interpolation syntax, and a URL-encoded password (one
# from DATABASE_PASSWORD_FILE, say) can contain it.
config.set_main_option("sqlalchemy.url", settings.database_url.replace("%", "%%"))

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """Emit SQL without a live database connection."""
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations against a live database connection.

    A caller that passes its own connection in `config.attributes["connection"]`
    (`personalos.persistence.backups.migrate`, restoring into a database other
    than DATABASE_URL's) has the migrations run on that connection instead.
    """
    given = config.attributes.get("connection")
    if given is not None:
        context.configure(connection=given, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()
        return

    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
