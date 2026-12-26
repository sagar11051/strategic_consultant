"""
The studio server: `strategic-consultant studio`.

There is no sign-in, so it only listens on this computer, and only answers to this computer's own names.
Without that second check, a website could point its own name at 127.0.0.1 and read the runs.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, StringConstraints
from sqlalchemy import select
from starlette.middleware.trustedhost import TrustedHostMiddleware

from strategic_analyst.demo import content as demo
from strategic_analyst.integrations.apps import load_app_tools
from strategic_analyst.llm import MODELS
from strategic_analyst.memory import NAMESPACE_TYPES
from strategic_analyst.reports.blocks import split_report
from strategic_analyst.reports.pdf import attachment, render_pdf
from strategic_analyst.server.app import protect, serve_pages
from strategic_analyst.server.gates import Answer, show_gate
from strategic_analyst.settings import get_settings
from strategic_analyst.studio import board
from strategic_analyst.studio.records import Base, Event, MemoryVersion, Profile, Report, Run
from strategic_analyst.studio.service import NotNow, Studio
from strategic_analyst.tools.base import available_sources, register_app_tools

router = APIRouter(prefix="/api")

Short = Annotated[str, StringConstraints(strip_whitespace=True, max_length=200)]
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=8, max_length=2000)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, max_length=20_000)]


class ProfileIn(BaseModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
    role: Short = ""
    company: Short = ""
    about: Text = ""


class RunIn(BaseModel):
    profile_id: str
    query: Question
    notes: Text = ""


class AskIn(BaseModel):
    query: Question


class MemoryIn(BaseModel):
    content: Text


def studio_of(request: Request) -> Studio:
    return request.app.state.studio


def dump(row: Base, *without: str) -> dict[str, Any]:
    return {c.key: getattr(row, c.key) for c in row.__table__.columns if c.key not in without}


async def find[T: Base](request: Request, model: type[T], id_: str) -> T:
    async with studio_of(request).session() as s:
        row = await s.get(model, id_)
    if row is None:
        raise HTTPException(404, "That does not exist.")
    return row


@router.get("/studio")
async def read_studio(request: Request) -> dict:
    """What the page needs before it can show anything."""
    async with studio_of(request).session() as s:
        profiles = [dump(p) for p in await s.scalars(select(Profile).order_by(Profile.created_at))]
    is_demo = get_settings().demo
    return {
        "board": board.as_json(),
        "profiles": profiles,
        "sources": available_sources(),
        "model": "scripted replies" if is_demo else MODELS["primary"],
        "demo": {"question": demo.QUESTION, "notes": demo.NOTES} if is_demo else None,
    }


# ── People and memory ─────────────────────────────────────────────────────────


@router.post("/profiles", status_code=201)
async def create_profile(body: ProfileIn, request: Request) -> dict:
    return dump(await studio_of(request).add_profile(body.name, body.role, body.company, body.about))


@router.get("/profiles/{profile_id}/memory")
async def read_memory(profile_id: str, request: Request) -> dict:
    profile = await find(request, Profile, profile_id)
    async with studio_of(request).session() as s:
        history = await s.scalars(
            select(MemoryVersion)
            .where(MemoryVersion.profile_id == profile.id)
            .order_by(MemoryVersion.id.desc())
            .limit(200)
        )
        versions = [dump(v, "profile_id") for v in history]
    return {"current": await studio_of(request).memory(profile.id), "history": versions}


@router.put("/profiles/{profile_id}/memory/{namespace}", status_code=204)
async def edit_memory(profile_id: str, namespace: str, body: MemoryIn, request: Request) -> None:
    profile = await find(request, Profile, profile_id)
    if namespace not in NAMESPACE_TYPES:
        raise HTTPException(404, "There is no such profile.")
    await studio_of(request).edit_memory(profile.id, namespace, body.content)


# ── Runs ──────────────────────────────────────────────────────────────────────


@router.get("/runs")
async def list_runs(request: Request, profile: str = "") -> dict:
    query = select(Run).order_by(Run.created_at.desc()).limit(200)
    async with studio_of(request).session() as s:
        runs = [dump(r, "gate", "notes") for r in await s.scalars(query.where(Run.profile_id == profile))]
    return {"runs": runs, "sources": available_sources()}


@router.post("/runs", status_code=201)
async def start_run(body: RunIn, request: Request) -> dict:
    profile = await find(request, Profile, body.profile_id)
    # The scripted model only knows one case, so do not pretend to answer anything else.
    query, notes = (demo.QUESTION, demo.NOTES) if get_settings().demo else (body.query, body.notes)
    run = await studio_of(request).start(profile, query, notes)
    return {"id": run.id}


@router.get("/runs/{run_id}")
async def read_run(run_id: str, request: Request, after: int = 0) -> dict:
    """The run, and what has happened since event `after`."""
    run = await find(request, Run, run_id)
    async with studio_of(request).session() as s:
        events = await s.scalars(
            select(Event).where(Event.run_id == run_id, Event.id > after).order_by(Event.id)
        )
        happened = [{**e.data, "id": e.id, "kind": e.kind, "at": e.at} for e in events]
        reports = await s.scalars(
            select(Report).where(Report.run_id == run_id).order_by(Report.created_at.desc())
        )
        saved = [dump(r, "content", "run_id") for r in reports]
    return {**dump(run), "gate": show_gate(run.gate), "events": happened, "reports": saved}


async def _attempt(action: Any) -> None:
    try:
        await action
    except NotNow as exc:
        raise HTTPException(409, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


@router.post("/runs/{run_id}/answer", status_code=202)
async def answer_run(run_id: str, body: Answer, request: Request) -> None:
    await find(request, Run, run_id)
    await _attempt(studio_of(request).answer(run_id, body))


@router.post("/runs/{run_id}/ask", status_code=202)
async def ask_again(run_id: str, body: AskIn, request: Request) -> None:
    await find(request, Run, run_id)
    query = demo.QUESTION if get_settings().demo else body.query
    await _attempt(studio_of(request).ask(run_id, query))


@router.post("/runs/{run_id}/stop", status_code=202)
async def stop_run(run_id: str, request: Request) -> None:
    await find(request, Run, run_id)
    await _attempt(studio_of(request).stop(run_id))


@router.post("/runs/{run_id}/resume", status_code=202)
async def resume_run(run_id: str, request: Request) -> None:
    await find(request, Run, run_id)
    await _attempt(studio_of(request).resume(run_id))


@router.get("/runs/{run_id}/checkpoints")
async def list_checkpoints(run_id: str, request: Request) -> list[dict]:
    await find(request, Run, run_id)
    return await studio_of(request).checkpoints(run_id)


@router.get("/runs/{run_id}/state")
async def read_state(run_id: str, checkpoint: str, request: Request, namespace: str = "") -> dict:
    await find(request, Run, run_id)
    if not (values := await studio_of(request).state(run_id, checkpoint, namespace)):
        raise HTTPException(404, "That step was not saved.")
    return values


# ── Reports ───────────────────────────────────────────────────────────────────


@router.get("/reports/{report_id}")
async def read_report(report_id: str, request: Request) -> dict:
    report = await find(request, Report, report_id)
    return {**dump(report, "content"), "blocks": split_report(report.content)[1]}


@router.get("/reports/{report_id}/pdf")
async def download_pdf(report_id: str, request: Request) -> Response:
    report = await find(request, Report, report_id)
    profile = await find(request, Profile, (await find(request, Run, report.run_id)).profile_id)
    pdf = await asyncio.to_thread(
        render_pdf,
        report.content,
        title=report.title,
        summary=report.summary,
        company=profile.company,
        author=profile.name,
        created=report.created_at.astimezone().date(),
        notice=demo.NOTICE if get_settings().demo else "",
    )
    return Response(pdf, media_type="application/pdf", headers=attachment(report.title, "pdf"))


@router.get("/reports/{report_id}/markdown")
async def download_markdown(report_id: str, request: Request) -> Response:
    report = await find(request, Report, report_id)
    return Response(report.content, media_type="text/markdown", headers=attachment(report.title, "md"))


# ── Application ───────────────────────────────────────────────────────────────


async def _seed_demo(studio: Studio) -> None:
    async with studio.session() as s:
        if await s.scalar(select(Profile.id).limit(1)):
            return
    await studio.add_profile(demo.USER_NAME, demo.USER_ROLE, demo.COMPANY, memory=demo.MEMORY)


def create_app(folder: Path) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings = get_settings()
        async with Studio.open(folder) as studio:
            if settings.demo:
                await _seed_demo(studio)
            else:
                for tools in (await load_app_tools(settings.mcp_config)).values():
                    register_app_tools(tools)
            app.state.studio = studio
            yield

    app = FastAPI(
        title="Strategic Consultant Studio",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    protect(app)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    app.include_router(router)
    serve_pages(app, "studio.html")
    return app
