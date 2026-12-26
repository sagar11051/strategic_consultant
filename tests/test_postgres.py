"""The production setup: checkpoints, memory, and workspace data in Postgres. Needs TEST_POSTGRES_URL."""

from __future__ import annotations

import httpx
import pytest

from conftest import POSTGRES
from strategic_analyst.server.app import create_app, lifespan
from strategic_analyst.settings import Settings
from test_workspace import PASSWORD, add_user

pytestmark = pytest.mark.skipif(not POSTGRES, reason="TEST_POSTGRES_URL is not set")


async def test_a_paused_run_and_memory_survive_a_restart(monkeypatch, database_url):
    # The server runs as in production; only the model and document search stay scripted.
    live = Settings(supabase_db_url=database_url)
    monkeypatch.setattr("strategic_analyst.server.app.get_settings", lambda: live)
    monkeypatch.setattr("strategic_analyst.server.routes.get_settings", lambda: live)
    login = {"email": "sam@other.example", "password": PASSWORD}

    first = create_app()
    async with lifespan(first):
        await add_user()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(first), base_url="http://test") as api:
            await api.post("/api/login", json=login)
            await api.put("/api/context/user_profile", json={"content": "Name: Sam"})
            run_id = (await api.post("/api/runs", json={"query": "Is a weekly container worth it?"})).json()[
                "id"
            ]
            await first.state.runs.wait(run_id)
            assert (await api.get(f"/api/runs/{run_id}")).json()["gate"]["kind"] == "plan"

    second = create_app()
    async with lifespan(second):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(second), base_url="http://test") as api:
            await api.post("/api/login", json=login)
            assert (await api.get("/api/context")).json()["current"]["user_profile"] == "Name: Sam"
            assert (await api.get(f"/api/runs/{run_id}")).json()["status"] == "awaiting_review"
            for expected in ("discoveries", "report", None):
                sent = await api.post(f"/api/runs/{run_id}/answer", json={"type": "accept"})
                assert sent.status_code == 202
                await second.state.runs.wait(run_id)
                run = (await api.get(f"/api/runs/{run_id}")).json()
                assert (run["gate"] or {"kind": None})["kind"] == expected, run["error"]
            assert run["status"] == "completed"
            pdf = await api.get(f"/api/reports/{run['report_id']}/pdf")
            assert pdf.content.startswith(b"%PDF")
