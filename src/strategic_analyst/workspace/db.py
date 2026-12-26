"""Database engine for workspace data: SQLite locally, Postgres (Supabase) in production."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from sqlalchemy import event, make_url, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from strategic_analyst.workspace.models import SCHEMA, Base

_sessions: async_sessionmaker[AsyncSession] | None = None


def open_engine(url: str) -> AsyncEngine:
    parsed = make_url(url)
    if parsed.get_backend_name() != "sqlite":
        return create_async_engine(url, pool_pre_ping=True)

    if parsed.database and parsed.database != ":memory:":
        Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)
    engine = create_async_engine(url, execution_options={"schema_translate_map": {SCHEMA: None}})

    @event.listens_for(engine.sync_engine, "connect")
    def _pragmas(connection, _record) -> None:
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()

    return engine


async def connect(url: str) -> AsyncEngine:
    """Open the database, create any missing tables, and make it the one `session()` uses."""
    global _sessions
    engine = open_engine(url)
    async with engine.begin() as conn:
        if engine.dialect.name != "sqlite":
            await conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}"))
        await conn.run_sync(Base.metadata.create_all)

    _sessions = async_sessionmaker(engine, expire_on_commit=False)
    return engine


@asynccontextmanager
async def session() -> AsyncIterator[AsyncSession]:
    """A session that commits on success and rolls back on error."""
    if _sessions is None:
        raise RuntimeError("The workspace database is not connected.")
    async with _sessions() as s, s.begin():
        yield s
