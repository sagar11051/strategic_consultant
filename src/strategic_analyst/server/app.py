"""The dashboard server: API, built frontend, and the research graph, in one process."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from strategic_analyst.integrations.apps import load_app_tools
from strategic_analyst.main_graph import build_graph
from strategic_analyst.server.routes import router
from strategic_analyst.server.runs import RunService
from strategic_analyst.settings import get_settings
from strategic_analyst.tools.base import register_app_tools
from strategic_analyst.workspace import db

logger = logging.getLogger(__name__)
WEB_DIST = Path(__file__).resolve().parents[3] / "web" / "dist"

_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
    "frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "same-origin",
}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    async with AsyncExitStack() as stack:
        engine = await db.connect(settings.database_url)
        stack.push_async_callback(engine.dispose)

        if settings.demo:
            from strategic_analyst.demo.seed import seed

            async with db.session() as s:
                await seed(s)

        if settings.supabase_db_url and not settings.demo:
            from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
            from langgraph.store.postgres.aio import AsyncPostgresStore

            url = settings.supabase_db_url
            checkpointer = await stack.enter_async_context(AsyncPostgresSaver.from_conn_string(url))
            store = await stack.enter_async_context(AsyncPostgresStore.from_conn_string(url))
            await checkpointer.setup()
            await store.setup()
        else:
            checkpointer, store = MemorySaver(), InMemoryStore()

        app.state.app_tools = {} if settings.demo else await load_app_tools(settings.mcp_config)
        for tools in app.state.app_tools.values():
            register_app_tools(tools)

        app.state.runs = RunService(build_graph(store=store, checkpointer=checkpointer), store)
        await app.state.runs.recover()
        stack.push_async_callback(app.state.runs.shutdown)
        yield


def protect(app: FastAPI) -> None:
    """Refuse writes from other sites, and send the headers that keep model text from running as code."""

    @app.middleware("http")
    async def guard(request: Request, call_next) -> Response:
        # A browser always sends Origin on cross-site writes.
        origin = request.headers.get("origin")
        if request.method not in ("GET", "HEAD", "OPTIONS") and origin:
            if urlsplit(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail": "Cross-site request refused."}, status_code=403)
        response = await call_next(request)
        for name, value in _HEADERS.items():
            response.headers.setdefault(name, value)
        if request.url.path.startswith("/api"):
            response.headers["Cache-Control"] = "no-store"
        return response


def serve_pages(app: FastAPI, index: str) -> None:
    """Built files, or `index` for the app's own routes. Add this after the API."""

    @app.get("/api/{path:path}", include_in_schema=False)
    async def unknown_api(path: str) -> Response:
        return JSONResponse({"detail": "Not found."}, status_code=404)

    @app.get("/{path:path}", include_in_schema=False)
    async def page(path: str) -> Response:
        if not (WEB_DIST / index).is_file():
            return Response(
                "The pages are not built. Run: npm --prefix web ci && npm --prefix web run build\n", 503
            )
        file = (WEB_DIST / path).resolve()
        if path and file.is_file() and file.is_relative_to(WEB_DIST):
            immutable = (
                {"Cache-Control": "public, max-age=31536000, immutable"}
                if path.startswith("assets/")
                else None
            )
            return FileResponse(file, headers=immutable)
        return FileResponse(WEB_DIST / index, headers={"Cache-Control": "no-cache"})


def create_app() -> FastAPI:
    app = FastAPI(
        title="Strategic Consultant", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None
    )
    protect(app)
    app.include_router(router)
    serve_pages(app, "index.html")
    return app
