"""
Shared fixtures. Tests run the real graph, database, and API against the offline demo model.

They use SQLite. To run them on Postgres too, set TEST_POSTGRES_URL to a server where the user may create
databases, such as postgresql://postgres:postgres@localhost:5432/postgres. Each test gets its own database.
"""

from __future__ import annotations

import os
import uuid

import httpx
import pytest
from langgraph.store.memory import InMemoryStore

from strategic_analyst.server.app import create_app, lifespan
from strategic_analyst.settings import Settings, get_settings
from strategic_analyst.workspace import db

POSTGRES = os.getenv("TEST_POSTGRES_URL", "")


@pytest.fixture
def database_url(tmp_path):
    if not POSTGRES:
        yield f"sqlite+aiosqlite:///{tmp_path}/test.db"
        return
    import psycopg
    from psycopg.conninfo import conninfo_to_dict

    name = f"test_{uuid.uuid4().hex}"
    with psycopg.connect(POSTGRES, autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name}")
        c = conninfo_to_dict(POSTGRES)
        login = f"{c['user']}:{c.get('password', '')}@"
        host = c.get("host", "localhost")
        # A host that is a folder means a Unix socket.
        yield (
            f"postgresql://{login}/{name}?host={host}"
            if host.startswith("/")
            else f"postgresql://{login}{host}:{c.get('port', 5432)}/{name}"
        )
        admin.execute(f"DROP DATABASE {name} WITH (FORCE)")


@pytest.fixture(autouse=True)
def settings(monkeypatch, database_url):
    """Demo settings for every test. No .env is read and nothing can reach a real service."""
    get_settings.cache_clear()
    monkeypatch.setenv("DEMO_PACE", "0")
    value = Settings(demo=True, workspace_db_url=database_url)
    use_settings(monkeypatch, value)
    return value


def use_settings(monkeypatch, value: Settings) -> None:
    import sys

    for name, module in list(sys.modules.items()):
        if name.startswith("strategic_analyst") and hasattr(module, "get_settings"):
            monkeypatch.setattr(module, "get_settings", lambda: value)


@pytest.fixture
def store():
    return InMemoryStore()


@pytest.fixture
async def app():
    application = create_app()
    async with lifespan(application):
        yield application


@pytest.fixture
async def anonymous(app):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
        yield client


@pytest.fixture
async def api(anonymous):
    """Signed in as the demo user."""
    assert (await anonymous.post("/api/demo-login")).status_code == 204
    return anonymous


@pytest.fixture
async def database(settings):
    engine = await db.connect(settings.database_url)
    yield engine
    await engine.dispose()
