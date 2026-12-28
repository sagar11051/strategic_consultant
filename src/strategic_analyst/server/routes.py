"""JSON API for the dashboard. Every query is limited to the signed-in user's workspace."""

from __future__ import annotations

import asyncio
import csv
import io
import logging
import re
from datetime import date, timedelta
from typing import Annotated, Any, Literal, TypeVar

import httpx
from fastapi import APIRouter, File, HTTPException, Request, Response, UploadFile
from pydantic import BaseModel, StringConstraints
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from strategic_analyst.demo import content as demo
from strategic_analyst.intake.extract import MAX_CHARS, extract_fields, read_file
from strategic_analyst.intake.rules import FIELD_NAMES, FIELDS, check_order, status_for
from strategic_analyst.integrations import mail, order_webhook
from strategic_analyst.integrations.crm import get_crm
from strategic_analyst.llm import MODELS, ModelNotConnected, get_llm
from strategic_analyst.memory import NAMESPACE_TYPES
from strategic_analyst.prompts import COMMITMENT_EXTRACTION_PROMPT, EMAIL_DRAFT_PROMPT
from strategic_analyst.reports.blocks import link_citations, split_report, split_sources
from strategic_analyst.reports.pdf import attachment, render_pdf
from strategic_analyst.schemas import EmailDraft, ExtractedCommitments
from strategic_analyst.server import auth
from strategic_analyst.server.auth import CurrentUser
from strategic_analyst.server.gates import Answer, show_gate
from strategic_analyst.server.runs import RunService
from strategic_analyst.settings import get_settings
from strategic_analyst.tools.base import available_sources
from strategic_analyst.workspace import ask, priorities
from strategic_analyst.workspace.briefs import client_brief
from strategic_analyst.workspace.db import session
from strategic_analyst.workspace.links import source_links
from strategic_analyst.workspace.models import (
    Activity,
    Base,
    Client,
    Commitment,
    Contact,
    Decision,
    Draft,
    MemorySnapshot,
    Order,
    Project,
    Question,
    Report,
    Run,
    RunEvent,
    User,
    now,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")

Short = Annotated[str, StringConstraints(strip_whitespace=True, max_length=300)]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, max_length=20_000)]
Required = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=20_000)]
Stage = Literal["lead", "contacted", "proposal", "pilot", "active", "paused", "closed"]
ProjectStatus = Literal["proposed", "active", "paused", "done"]

T = TypeVar("T", bound=Base)


# ── Helpers ───────────────────────────────────────────────────────────────────


def dump(row: Base, *extra: str, without: tuple[str, ...] = ()) -> dict[str, Any]:
    """A row's own columns, plus `client_name` when it has a client."""
    data = {
        c.key: getattr(row, c.key) for c in row.__table__.columns if c.key not in {"workspace_id", *without}
    }
    if "client" in extra:
        client = row.client  # type: ignore[attr-defined]
        data["client_name"] = client.name if client else ""
    return data


async def owned[T: Base](s: AsyncSession, model: type[T], id_: str, user: User, *options: Any) -> T:
    row = await s.scalar(
        select(model).where(model.id == id_, model.workspace_id == user.workspace_id).options(*options)  # type: ignore[attr-defined]
    )
    if row is None:
        raise HTTPException(404, "That record does not exist.")
    return row


async def rows[T: Base](
    s: AsyncSession, model: type[T], user: User, *where: Any, order: Any, limit: int = 200
) -> list[T]:
    query = select(model).where(model.workspace_id == user.workspace_id, *where)  # type: ignore[attr-defined]
    return list(await s.scalars(query.order_by(*order).limit(limit)))


def apply(row: Base, changes: BaseModel) -> None:
    for key, value in changes.model_dump(exclude_unset=True).items():
        setattr(row, key, value)


def runs_service(request: Request) -> RunService:
    return request.app.state.runs


_DUE_ORDER = (Commitment.due_on.is_(None), Commitment.due_on, Commitment.created_at)
_NEWEST_DECISION = (Decision.decided_on.desc(), Decision.created_at.desc())


# ── Sign-in ───────────────────────────────────────────────────────────────────


class Login(BaseModel):
    email: Annotated[str, StringConstraints(max_length=320)]
    password: Annotated[str, StringConstraints(max_length=500)]


@router.get("/session")
async def read_session(request: Request) -> dict:
    demo_mode = get_settings().demo
    try:
        user = await auth.current_user(request)
    except HTTPException:
        return {"user": None, "demo": demo_mode}
    return {
        "user": {
            "name": user.name,
            "email": user.email,
            "role": user.role_title,
            "company": user.workspace.name,
        },
        "demo": demo_mode,
    }


@router.post("/login", status_code=204)
async def login(body: Login, request: Request, response: Response) -> None:
    user = await auth.authenticate(body.email, body.password, request.client.host if request.client else "")
    await auth.start_session(user, response)


@router.post("/demo-login", status_code=204)
async def demo_login(response: Response) -> None:
    if not get_settings().demo:
        raise HTTPException(404)
    async with session() as s:
        user = await s.scalar(select(User).where(User.email == demo.USER_EMAIL))
    await auth.start_session(user, response)


@router.post("/logout", status_code=204)
async def logout(request: Request, response: Response) -> None:
    await auth.end_session(request, response)


# ── Today ─────────────────────────────────────────────────────────────────────


@router.get("/today")
async def today(user: CurrentUser) -> dict:
    async with session() as s:
        waiting_runs = await rows(
            s, Run, user, Run.status == "awaiting_review", order=[Run.updated_at.desc()]
        )
        active_runs = await rows(s, Run, user, Run.status == "running", order=[Run.updated_at.desc()])
        orders = await rows(
            s,
            Order,
            user,
            Order.status.in_(["needs_review", "ready", "delivery_failed"]),
            order=[Order.created_at],
        )
        drafts = await rows(s, Draft, user, Draft.status == "draft", order=[Draft.created_at])
        suggested = await rows(
            s, Commitment, user, Commitment.status == "suggested", order=[Commitment.created_at]
        )
        horizon = date.today() + timedelta(days=priorities.HORIZON)
        due = await rows(
            s, Commitment, user, Commitment.status == "open", Commitment.due_on <= horizon, order=_DUE_ORDER
        )
        decisions = await rows(
            s, Decision, user, Decision.status == "standing", order=_NEWEST_DECISION, limit=3
        )
        board = await priorities.load_board(s, user.workspace_id)
        projects = await rows(
            s,
            Project,
            user,
            Project.status.in_(["proposed", "active"]),
            order=[Project.due_on.is_(None), Project.due_on],
        )
        reports = await rows(s, Report, user, order=[Report.created_at.desc()], limit=4)
    today_ = date.today()
    return {
        "next": priorities.next_steps(board, today_),
        "risks": priorities.risks(board, today_),
        "calendar": priorities.calendar(board, today_),
        "decisions": [dump(d, "client") for d in decisions],
        "waiting_runs": [
            {**dump(r, "client", without=("gate",)), "gate_kind": (r.gate or {}).get("kind")}
            for r in waiting_runs
        ],
        "active_runs": [dump(r, "client", without=("gate",)) for r in active_runs],
        "orders": [_order(o) for o in orders],
        "drafts": [dump(d, "client") for d in drafts],
        "suggested": [dump(c, "client") for c in suggested],
        "due": [dump(c, "client") for c in due],
        "projects": [dump(p, "client") for p in projects],
        "reports": [dump(r, "client", without=("content",)) for r in reports],
    }


# ── Clients and projects ──────────────────────────────────────────────────────


class ClientIn(BaseModel):
    name: Name
    domain: Short = ""
    industry: Short = ""
    location: Short = ""
    stage: Stage = "lead"
    summary: Text = ""
    next_step: Text = ""


class ClientPatch(BaseModel):
    name: Name | None = None
    domain: Short | None = None
    industry: Short | None = None
    location: Short | None = None
    stage: Stage | None = None
    summary: Text | None = None
    next_step: Text | None = None


class ContactIn(BaseModel):
    name: Name
    email: Short = ""
    title: Short = ""


class NoteIn(BaseModel):
    body: Required
    find_commitments: bool = True


class CRMNoteIn(BaseModel):
    body: Required


class ProjectIn(BaseModel):
    client_id: str
    name: Name
    goal: Text = ""
    next_step: Text = ""
    status: ProjectStatus = "proposed"
    due_on: date | None = None


class ProjectPatch(BaseModel):
    name: Name | None = None
    goal: Text | None = None
    next_step: Text | None = None
    status: ProjectStatus | None = None
    due_on: date | None = None


@router.get("/clients")
async def list_clients(user: CurrentUser) -> list[dict]:
    async with session() as s:
        clients = await rows(s, Client, user, order=[Client.updated_at.desc()])
        open_counts = dict(
            (
                await s.execute(
                    select(Commitment.client_id, func.count())
                    .where(Commitment.workspace_id == user.workspace_id, Commitment.status == "open")
                    .group_by(Commitment.client_id)
                )
            ).all()
        )
    return [{**dump(c), "open_commitments": open_counts.get(c.id, 0)} for c in clients]


@router.post("/clients", status_code=201)
async def create_client(body: ClientIn, user: CurrentUser) -> dict:
    async with session() as s:
        client = Client(workspace_id=user.workspace_id, **body.model_dump())
        s.add(client)
        await s.flush()
        return dump(client)


@router.get("/clients/{client_id}")
async def read_client(client_id: str, user: CurrentUser) -> dict:
    async with session() as s:
        client = await owned(s, Client, client_id, user, selectinload(Client.contacts))
        activity = await rows(
            s, Activity, user, Activity.client_id == client_id, order=[Activity.created_at.desc()], limit=50
        )
        commitments = await rows(
            s,
            Commitment,
            user,
            Commitment.client_id == client_id,
            Commitment.status.in_(["suggested", "open"]),
            order=_DUE_ORDER,
        )
        projects = await rows(
            s, Project, user, Project.client_id == client_id, order=[Project.created_at.desc()]
        )
        decisions = await rows(s, Decision, user, Decision.client_id == client_id, order=_NEWEST_DECISION)
        reports = await rows(s, Report, user, Report.client_id == client_id, order=[Report.created_at.desc()])
        drafts = await rows(s, Draft, user, Draft.client_id == client_id, order=[Draft.created_at.desc()])
    crm = get_crm()
    return {
        **dump(client),
        "contacts": [dump(c) for c in client.contacts],
        "activity": [dump(a) for a in activity],
        "commitments": [dump(c, "client") for c in commitments],
        "projects": [dump(p, "client") for p in projects],
        "decisions": [dump(d, "client") for d in decisions],
        "reports": [dump(r, without=("content",)) for r in reports],
        "drafts": [dump(d, "client") for d in drafts],
        "crm_connected": bool(crm and client.crm_source == crm.name),
    }


@router.patch("/clients/{client_id}")
async def update_client(client_id: str, body: ClientPatch, user: CurrentUser) -> dict:
    async with session() as s:
        client = await owned(s, Client, client_id, user)
        before = client.stage
        apply(client, body)
        if client.stage != before:
            s.add(
                Activity(
                    workspace_id=user.workspace_id,
                    client_id=client.id,
                    kind="stage",
                    author=user.name,
                    body=f"Moved from {before} to {client.stage}",
                )
            )
        await s.flush()
        return dump(client)


@router.post("/clients/{client_id}/contacts", status_code=201)
async def add_contact(client_id: str, body: ContactIn, user: CurrentUser) -> dict:
    async with session() as s:
        await owned(s, Client, client_id, user)
        contact = Contact(client_id=client_id, **body.model_dump())
        s.add(contact)
        await s.flush()
        return dump(contact)


@router.post("/clients/{client_id}/notes", status_code=201)
async def add_note(client_id: str, body: NoteIn, user: CurrentUser) -> dict:
    """Save a note, then list any promises in it as suggestions for someone to confirm."""
    async with session() as s:
        await owned(s, Client, client_id, user)
        note = Activity(
            workspace_id=user.workspace_id, client_id=client_id, kind="note", body=body.body, author=user.name
        )
        s.add(note)

    found: list[Commitment] = []
    warning = ""
    if body.find_commitments:
        try:
            found = await _find_commitments(note, user)
        except Exception:
            logger.exception("Commitment extraction failed")
            warning = "The note is saved, but it could not be checked for commitments."
        async with session() as s:
            s.add_all(found)
    return {"note": dump(note), "suggested": len(found), "warning": warning}


async def _find_commitments(note: Activity, user: User) -> list[Commitment]:
    result: ExtractedCommitments = await (
        get_llm("utility", temperature=0.0)
        .with_structured_output(ExtractedCommitments)
        .ainvoke(
            [
                {
                    "role": "system",
                    "content": COMMITMENT_EXTRACTION_PROMPT.format(
                        today=date.today().isoformat(), our_company=user.workspace.name
                    ),
                },
                {"role": "user", "content": note.body},
            ]
        )
    )
    source = " ".join(note.body.split()).casefold()
    found = []
    for c in result.commitments:
        quote = " ".join(c.quote.split())
        if not quote or quote.casefold() not in source:
            continue  # the model must be able to point at the words
        try:
            due = date.fromisoformat(c.due_on) if c.due_on else None
        except ValueError:
            due = None
        found.append(
            Commitment(
                workspace_id=user.workspace_id,
                client_id=note.client_id,
                statement=c.statement,
                owner=c.owner,
                owner_name=c.owner_name[:200],
                due_on=due,
                status="suggested",
                quote=quote,
                source_id=note.id,
            )
        )
    return found


@router.post("/clients/{client_id}/crm-note", status_code=201)
async def add_crm_note(client_id: str, body: CRMNoteIn, user: CurrentUser) -> dict:
    """Write a note to the client's CRM timeline. Only ever runs when someone presses the button."""
    crm = get_crm()
    async with session() as s:
        client = await owned(s, Client, client_id, user)
    if crm is None or client.crm_source != crm.name or not client.crm_id:
        raise HTTPException(409, "This client is not linked to a connected CRM.")
    try:
        note_id = await crm.add_note(client.crm_id, body.body)
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"{crm.name} did not accept the note. {_reason(exc)}") from exc
    async with session() as s:
        activity = Activity(
            workspace_id=user.workspace_id,
            client_id=client_id,
            kind="crm",
            author=user.name,
            body=f"Added to {crm.name}: {body.body}",
            ref_id=note_id[:64],
        )
        s.add(activity)
    return dump(activity)


@router.post("/crm/sync")
async def sync_crm(user: CurrentUser) -> dict:
    """Pull companies and contacts. Stage, summary, and next step stay as set here."""
    crm = get_crm()
    if crm is None:
        raise HTTPException(409, "No CRM is connected.")
    try:
        companies = await crm.list_companies()
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"{crm.name} could not be read. {_reason(exc)}") from exc

    added = updated = 0
    async with session() as s:
        existing = {
            c.crm_id: c
            for c in await s.scalars(
                select(Client)
                .where(Client.workspace_id == user.workspace_id, Client.crm_source == crm.name)
                .options(selectinload(Client.contacts))
            )
        }
        for company in companies:
            client = existing.get(company.id)
            if client is None:
                client = Client(
                    workspace_id=user.workspace_id,
                    crm_source=crm.name,
                    crm_id=company.id,
                    name=company.name[:300],
                    contacts=[],
                )
                s.add(client)
                added += 1
            else:
                updated += 1
            client.name = company.name[:300]
            for key in ("domain", "industry", "location"):
                if value := getattr(company, key):
                    setattr(client, key, value)
            known = {c.crm_id: c for c in client.contacts}
            for person in company.contacts:
                contact = known.get(person.id)
                if contact is None:
                    contact = Contact(crm_id=person.id)
                    client.contacts.append(contact)
                contact.name, contact.email, contact.title = (
                    person.name[:300],
                    person.email[:320],
                    person.title[:200],
                )
    return {"crm": crm.name, "added": added, "updated": updated}


def _reason(exc: httpx.HTTPError) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return (
            "Check the access token and its scopes."
            if code in (401, 403)
            else f"It answered with HTTP {code}."
        )
    return "It could not be reached."


@router.get("/projects")
async def list_projects(user: CurrentUser) -> list[dict]:
    async with session() as s:
        found = await rows(s, Project, user, order=[Project.due_on.is_(None), Project.due_on])
    return [dump(p, "client") for p in found]


@router.post("/projects", status_code=201)
async def create_project(body: ProjectIn, user: CurrentUser) -> dict:
    async with session() as s:
        await owned(s, Client, body.client_id, user)
        project = Project(workspace_id=user.workspace_id, **body.model_dump())
        s.add(project)
        await s.flush()
        return dump(project)


@router.patch("/projects/{project_id}")
async def update_project(project_id: str, body: ProjectPatch, user: CurrentUser) -> dict:
    async with session() as s:
        project = await owned(s, Project, project_id, user)
        apply(project, body)
        await s.flush()
        return dump(project, "client")


# ── Commitments ───────────────────────────────────────────────────────────────


class CommitmentIn(BaseModel):
    statement: Name
    client_id: str | None = None
    owner: Literal["us", "them"] = "us"
    owner_name: Short = ""
    due_on: date | None = None


class CommitmentPatch(BaseModel):
    statement: Name | None = None
    owner: Literal["us", "them"] | None = None
    due_on: date | None = None
    status: Literal["open", "done", "dropped"] | None = None


@router.get("/commitments")
async def list_commitments(user: CurrentUser) -> list[dict]:
    async with session() as s:
        found = await rows(s, Commitment, user, Commitment.status != "dropped", order=_DUE_ORDER)
    return [dump(c, "client") for c in found]


@router.post("/commitments", status_code=201)
async def create_commitment(body: CommitmentIn, user: CurrentUser) -> dict:
    async with session() as s:
        if body.client_id:
            await owned(s, Client, body.client_id, user)
        commitment = Commitment(workspace_id=user.workspace_id, **body.model_dump())
        s.add(commitment)
        await s.flush()
        return dump(commitment)


@router.patch("/commitments/{commitment_id}")
async def update_commitment(commitment_id: str, body: CommitmentPatch, user: CurrentUser) -> dict:
    async with session() as s:
        commitment = await owned(s, Commitment, commitment_id, user)
        apply(commitment, body)
        await s.flush()
        return dump(commitment, "client")


# ── Decisions ─────────────────────────────────────────────────────────────────


class DecisionIn(BaseModel):
    statement: Name
    reason: Text = ""
    client_id: str | None = None
    decided_on: date | None = None
    review_on: date | None = None


class DecisionPatch(BaseModel):
    statement: Name | None = None
    reason: Text | None = None
    review_on: date | None = None
    status: Literal["standing", "replaced"] | None = None


@router.get("/decisions")
async def list_decisions(user: CurrentUser) -> list[dict]:
    async with session() as s:
        found = await rows(s, Decision, user, order=_NEWEST_DECISION)
    return [dump(d, "client") for d in found]


@router.post("/decisions", status_code=201)
async def create_decision(body: DecisionIn, user: CurrentUser) -> dict:
    async with session() as s:
        if body.client_id:
            await owned(s, Client, body.client_id, user)
        decision = Decision(
            workspace_id=user.workspace_id,
            decided_by=user.name,
            **{**body.model_dump(), "decided_on": body.decided_on or date.today()},
        )
        s.add(decision)
        await s.flush()
        return dump(decision)


@router.patch("/decisions/{decision_id}")
async def update_decision(decision_id: str, body: DecisionPatch, user: CurrentUser) -> dict:
    async with session() as s:
        decision = await owned(s, Decision, decision_id, user)
        apply(decision, body)
        await s.flush()
        return dump(decision, "client")


# ── Ask ───────────────────────────────────────────────────────────────────────


class QuestionIn(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=5, max_length=500)]


@router.get("/ask")
async def list_questions(user: CurrentUser) -> dict:
    """Earlier questions, some to start from, and what the answers can draw on."""
    demo_mode = get_settings().demo
    async with session() as s:
        board = await priorities.load_board(s, user.workspace_id)
        records = await ask.gather(s, user.workspace_id, board)
        earlier = await rows(s, Question, user, order=[Question.created_at.desc()], limit=20)
    return {
        "examples": ask.examples(board),
        "unanswerable": demo.UNANSWERABLE if demo_mode else None,
        "scope": ask.scope(records),
        "recent": [{**dump(q, without=("answer",)), "found": q.answer.get("found", False)} for q in earlier],
    }


@router.post("/ask", status_code=201)
async def ask_question(body: QuestionIn, user: CurrentUser) -> dict:
    try:
        answer = await ask.answer_question(user.workspace_id, user.workspace.name, body.question)
    except ModelNotConnected as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        logger.exception("A question could not be answered")
        raise HTTPException(502, "The question could not be answered just now. Try again.") from exc
    async with session() as s:
        question = Question(
            workspace_id=user.workspace_id, author=user.name, question=body.question, answer=answer
        )
        s.add(question)
    return {"id": question.id}


@router.get("/ask/{question_id}")
async def read_question(question_id: str, user: CurrentUser) -> dict:
    async with session() as s:
        question = await owned(s, Question, question_id, user)
        changed = await ask.changed_since(s, question.answer.get("sources", []))
    answer = question.answer
    sources = [{**x, "changed": x["id"] in changed} for x in answer.get("sources", [])]
    return {**dump(question, without=("answer",)), **answer, "sources": sources}


@router.get("/documents/{slug}")
async def read_document(slug: str, user: CurrentUser) -> dict:
    """The invented documents of the demo. A real company's files stay where they are kept."""
    if get_settings().demo:
        from strategic_analyst.demo.search import documents

        for d in documents():
            if d["slug"] == slug:
                return {"title": d["title"], "content": d["content"], "updated_at": d["updated_at"]}
    raise HTTPException(404, "That document is not kept in this workspace.")


# ── Research runs ─────────────────────────────────────────────────────────────


class RunIn(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=8, max_length=2000)]
    client_id: str | None = None


@router.get("/runs")
async def list_runs(user: CurrentUser) -> dict:
    async with session() as s:
        found = await rows(s, Run, user, order=[Run.created_at.desc()], limit=100)
    return {
        "runs": [dump(r, "client", without=("gate",)) for r in found],
        "sources": available_sources(user.workspace_id),
        "demo_question": demo.QUESTION if get_settings().demo else None,
    }


@router.post("/runs", status_code=201)
async def create_run(body: RunIn, user: CurrentUser, request: Request) -> dict:
    query, client_id = body.query, body.client_id
    async with session() as s:
        if get_settings().demo:
            # The scripted model only knows one case, so do not pretend to answer anything else.
            query = demo.QUESTION
            client_id = await s.scalar(
                select(Client.id).where(Client.workspace_id == user.workspace_id, Client.crm_id == "demo-1")
            )
        elif client_id:
            await owned(s, Client, client_id, user)
        run = Run(workspace_id=user.workspace_id, user_id=user.id, client_id=client_id, query=query)
        s.add(run)
    await runs_service(request).start(run, user)
    return {"id": run.id}


@router.get("/runs/{run_id}")
async def read_run(run_id: str, user: CurrentUser) -> dict:
    async with session() as s:
        run = await owned(s, Run, run_id, user)
        events = await s.scalars(select(RunEvent).where(RunEvent.run_id == run_id).order_by(RunEvent.id))
        findings = (run.gate or {}).get("findings") or {}
        names = list(dict.fromkeys(x for f in findings.values() for x in f["sources"]))
        return {
            **dump(run, "client"),
            "gate": show_gate(run.gate),
            "events": [dump(e) for e in events],
            "sources": await source_links(s, user.workspace_id, names),
        }


@router.post("/runs/{run_id}/answer", status_code=202)
async def answer_run(run_id: str, body: Answer, user: CurrentUser, request: Request) -> None:
    async with session() as s:
        run = await owned(s, Run, run_id, user)
    if run.status != "awaiting_review" or not run.gate:
        raise HTTPException(409, "This run is not waiting for an answer.")
    try:
        response, note = body.resume(run.gate["kind"], user.name)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    if not await runs_service(request).answer(run_id, response, note):
        raise HTTPException(409, "Someone else has already answered.")


@router.post("/runs/{run_id}/retry", status_code=202)
async def retry_run(run_id: str, user: CurrentUser, request: Request) -> None:
    async with session() as s:
        run = await owned(s, Run, run_id, user)
        claimed = await s.execute(
            update(Run).where(Run.id == run_id, Run.status == "failed").values(status="running", error="")
        )
        if claimed.rowcount == 0:
            raise HTTPException(409, "Only a failed run can be retried.")
        s.add(RunEvent(run_id=run_id, kind="person", title=f"{user.name} restarted the run"))
        owner = await s.get(User, run.user_id)
    await runs_service(request).start(run, owner)


# ── Reports ───────────────────────────────────────────────────────────────────


@router.get("/reports")
async def list_reports(user: CurrentUser) -> list[dict]:
    async with session() as s:
        found = await rows(s, Report, user, order=[Report.created_at.desc()])
    return [dump(r, "client", without=("content",)) for r in found]


@router.get("/reports/{report_id}")
async def read_report(report_id: str, user: CurrentUser) -> dict:
    async with session() as s:
        report = await owned(s, Report, report_id, user)
        blocks, names = split_sources(split_report(report.content)[1])
        sources = await source_links(s, user.workspace_id, names)
    return {
        **dump(report, "client", without=("content",)),
        "blocks": link_citations(blocks, len(names)),
        "sources": sources,
    }


@router.get("/reports/{report_id}/pdf")
async def download_pdf(report_id: str, user: CurrentUser) -> Response:
    async with session() as s:
        report = await owned(s, Report, report_id, user)
    pdf = await asyncio.to_thread(
        render_pdf,
        report.content,
        title=report.title,
        summary=report.summary,
        client=report.client.name if report.client else "",
        company=user.workspace.name,
        author=report.author,
        created=report.created_at.astimezone().date(),
        notice=demo.NOTICE if get_settings().demo else "",
    )
    return Response(pdf, media_type="application/pdf", headers=attachment(report.title, "pdf"))


@router.get("/reports/{report_id}/markdown")
async def download_markdown(report_id: str, user: CurrentUser) -> Response:
    async with session() as s:
        report = await owned(s, Report, report_id, user)
    return Response(report.content, media_type="text/markdown", headers=attachment(report.title, "md"))


# ── Email drafts ──────────────────────────────────────────────────────────────


class DraftIn(BaseModel):
    client_id: str
    contact_id: str | None = None
    report_id: str | None = None
    goal: Annotated[str, StringConstraints(strip_whitespace=True, min_length=4, max_length=2000)]


class DraftPatch(BaseModel):
    to_email: Short | None = None
    subject: Short | None = None
    body: Text | None = None


@router.get("/drafts")
async def list_drafts(user: CurrentUser) -> list[dict]:
    async with session() as s:
        found = await rows(s, Draft, user, order=[Draft.created_at.desc()])
    return [dump(d, "client") for d in found]


@router.post("/drafts", status_code=201)
async def create_draft(body: DraftIn, user: CurrentUser, request: Request) -> dict:
    async with session() as s:
        client = await owned(s, Client, body.client_id, user, selectinload(Client.contacts))
        report = await owned(s, Report, body.report_id, user) if body.report_id else None
        brief = await client_brief(s, client)
    contact = next((c for c in client.contacts if c.id == body.contact_id), None)
    if contact is None and client.contacts:
        contact = client.contacts[0]
    if contact:
        brief = f"Writing to: {contact.name}\n{brief}"

    memory = await runs_service(request).read_memory(user)
    system = EMAIL_DRAFT_PROMPT.format(
        user_profile=memory["user_profile"],
        company_profile=memory["company_profile"],
        user_preferences=memory["user_preferences"],
        client_brief=brief,
        material=report.content[:12_000] if report else "None.",
    )
    try:
        draft: EmailDraft = await (
            get_llm("utility", temperature=0.4)
            .with_structured_output(EmailDraft)
            .ainvoke([{"role": "system", "content": system}, {"role": "user", "content": body.goal}])
        )
    except ModelNotConnected as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        logger.exception("Drafting an email failed")
        raise HTTPException(502, "The email could not be drafted just now. Try again.") from exc
    async with session() as s:
        row = Draft(
            workspace_id=user.workspace_id,
            client_id=client.id,
            report_id=body.report_id,
            to_email=contact.email if contact else "",
            subject=" ".join(draft.subject.split())[:300],
            body=draft.body,
            goal=body.goal,
        )
        s.add(row)
    return {"id": row.id}


@router.patch("/drafts/{draft_id}")
async def update_draft(draft_id: str, body: DraftPatch, user: CurrentUser) -> dict:
    """Editing an approved draft takes the approval back: it covered the old wording."""
    async with session() as s:
        draft = await owned(s, Draft, draft_id, user)
        if draft.status in ("sending", "sent"):
            raise HTTPException(409, "This email has already been sent.")
        apply(draft, body)
        draft.subject = " ".join(draft.subject.split())
        draft.status, draft.approved_by = "draft", ""
        await s.flush()
        return dump(draft, "client")


@router.post("/drafts/{draft_id}/approve")
async def approve_draft(draft_id: str, user: CurrentUser) -> dict:
    async with session() as s:
        draft = await owned(s, Draft, draft_id, user)
        if draft.status != "draft":
            raise HTTPException(409, "This draft has already been approved.")
        if not re.fullmatch(r"[^\s@<>,;]+@[^\s@<>,;]+\.[^\s@<>,;]+", draft.to_email):
            raise HTTPException(422, "Add one valid email address first.")
        if gap := re.search(r"\[[^\]\n]{2,60}\]", f"{draft.subject}\n{draft.body}"):
            raise HTTPException(422, f"Fill in the gap {gap[0]} first.")
        draft.status, draft.approved_by = "approved", user.name
        await s.flush()
        return dump(draft, "client")


def _message(draft: Draft, sender: str) -> Any:
    return mail.build_message(sender=sender, to=draft.to_email, subject=draft.subject, body=draft.body)


@router.get("/drafts/{draft_id}/eml")
async def download_draft(draft_id: str, user: CurrentUser) -> Response:
    async with session() as s:
        draft = await owned(s, Draft, draft_id, user)
    if draft.status == "draft":
        raise HTTPException(409, "Approve the draft first.")
    data = mail.as_eml(_message(draft, get_settings().smtp_from))
    return Response(data, media_type="message/rfc822", headers=attachment(draft.subject, "eml"))


@router.post("/drafts/{draft_id}/send")
async def send_draft(draft_id: str, user: CurrentUser) -> dict:
    if not get_settings().has_smtp:
        raise HTTPException(409, "No mail server is connected. Download the email instead.")
    async with session() as s:
        await owned(s, Draft, draft_id, user)
        claimed = await s.execute(
            update(Draft).where(Draft.id == draft_id, Draft.status == "approved").values(status="sending")
        )
        if claimed.rowcount == 0:
            raise HTTPException(409, "Only an approved draft can be sent, and only once.")
        draft = await s.get(Draft, draft_id, populate_existing=True)
    try:
        await mail.send(_message(draft, get_settings().smtp_from))
    except Exception as exc:
        logger.exception("Sending draft %s failed", draft_id)
        async with session() as s:
            await s.execute(update(Draft).where(Draft.id == draft_id).values(status="approved"))
        raise HTTPException(
            502, "The mail server did not accept this email. Nothing was marked as sent."
        ) from exc
    return await _mark_sent(draft_id, user)


@router.post("/drafts/{draft_id}/mark-sent")
async def mark_draft_sent(draft_id: str, user: CurrentUser) -> dict:
    """For people who send from their own mail app."""
    async with session() as s:
        draft = await owned(s, Draft, draft_id, user)
        if draft.status != "approved":
            raise HTTPException(409, "Approve the draft first.")
    return await _mark_sent(draft_id, user)


async def _mark_sent(draft_id: str, user: User) -> dict:
    async with session() as s:
        draft = await owned(s, Draft, draft_id, user)
        draft.status, draft.sent_at = "sent", now()
        if draft.client_id:
            s.add(
                Activity(
                    workspace_id=user.workspace_id,
                    client_id=draft.client_id,
                    kind="email",
                    author=user.name,
                    body=f"Emailed {draft.to_email}: {draft.subject}",
                    ref_id=draft.id,
                )
            )
        await s.flush()
        return dump(draft, "client")


# ── Orders ────────────────────────────────────────────────────────────────────


class OrderText(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=20, max_length=MAX_CHARS)]


class OrderPatch(BaseModel):
    values: dict[str, Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)]]


def _order(order: Order) -> dict:
    data = dump(order)
    data["blocked"] = any(i["level"] == "block" for i in order.issues)
    return data


async def _duplicate_of(s: AsyncSession, user: User, fields: dict, order_id: str | None) -> str | None:
    """Date of an earlier live order with the same customer and reference."""
    ref, customer = (fields.get(k, {}).get("value", "").casefold() for k in ("customer_ref", "customer"))
    if not ref:
        return None
    for other in await rows(
        s, Order, user, Order.status != "rejected", order=[Order.created_at.desc()], limit=500
    ):
        theirs = [other.fields.get(k, {}).get("value", "").casefold() for k in ("customer_ref", "customer")]
        if other.id != order_id and theirs == [ref, customer]:
            return other.created_at.date().isoformat()
    return None


async def _intake(text: str, name: str, user: User) -> dict:
    try:
        fields = await extract_fields(text)
    except ModelNotConnected as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        logger.exception("Order extraction failed")
        raise HTTPException(
            502, "The booking could not be read just now. Nothing was saved. Try again."
        ) from exc
    async with session() as s:
        duplicate = await _duplicate_of(s, user, fields, None)
        issues = check_order(fields, text, today=date.today(), duplicate_of=duplicate)
        order = Order(
            workspace_id=user.workspace_id,
            source_name=name[:300],
            source_text=text,
            fields=fields,
            issues=issues,
            corrected=[],
            status=status_for(issues),
        )
        s.add(order)
        await s.flush()
        return _order(order)


@router.get("/orders")
async def list_orders(user: CurrentUser) -> dict:
    async with session() as s:
        found = await rows(s, Order, user, order=[Order.created_at.desc()])
    settings = get_settings()
    return {
        "orders": [_order(o) for o in found],
        "fields": [{"name": f.name, "label": f.label, "required": f.required} for f in FIELDS],
        "destination": "Demo transport system"
        if settings.demo
        else "Transport system"
        if settings.order_webhook_url
        else None,
    }


@router.post("/orders", status_code=201)
async def create_order(body: OrderText, user: CurrentUser) -> dict:
    subject = re.search(r"^Subject:\s*(.+)$", body.text, re.MULTILINE)
    return await _intake(body.text, subject[1].strip() if subject else "Pasted booking", user)


@router.post("/orders/upload", status_code=201)
async def upload_order(user: CurrentUser, file: Annotated[UploadFile, File()]) -> dict:
    data = await file.read(10 * 1024 * 1024 + 1)
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(413, "Files can be up to 10 MB.")
    try:
        text = read_file(file.filename or "", data)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return await _intake(text, file.filename or "Upload", user)


@router.patch("/orders/{order_id}")
async def correct_order(order_id: str, body: OrderPatch, user: CurrentUser) -> dict:
    """Set fields by hand and check the whole order again."""
    if unknown := set(body.values) - set(FIELD_NAMES):
        raise HTTPException(422, f"Unknown field: {', '.join(sorted(unknown))}")
    async with session() as s:
        order = await owned(s, Order, order_id, user)
        if order.status not in ("needs_review", "ready"):
            raise HTTPException(409, "This order has already been decided.")
        order.fields = {**order.fields, **{k: {"value": v, "quote": ""} for k, v in body.values.items()}}
        order.corrected = sorted({*order.corrected, *body.values})
        duplicate = await _duplicate_of(s, user, order.fields, order.id)
        order.issues = check_order(
            order.fields,
            order.source_text,
            today=date.today(),
            duplicate_of=duplicate,
            corrected=set(order.corrected),
        )
        order.status = status_for(order.issues)
        await s.flush()
        return _order(order)


@router.post("/orders/{order_id}/accept")
async def accept_order(order_id: str, user: CurrentUser) -> dict:
    """Accept an order and hand it to the transport system, if one is connected."""
    settings = get_settings()
    async with session() as s:
        order = await owned(s, Order, order_id, user)
        if any(i["level"] == "block" for i in order.issues):
            raise HTTPException(409, "Fix the marked fields first.")
        sends = settings.demo or bool(settings.order_webhook_url)
        claimed = await s.execute(
            update(Order)
            .where(Order.id == order_id, Order.status.in_(["needs_review", "ready", "delivery_failed"]))
            .values(status="delivering" if sends else "accepted", decided_by=user.name)
        )
        if claimed.rowcount == 0:
            raise HTTPException(409, "This order has already been decided.")
        payload = {
            "order_id": order.id,
            "accepted_by": user.name,
            "fields": {k: v["value"] for k, v in order.fields.items() if v["value"]},
        }

    status, note = "accepted", "Ready to export. No transport system is connected."
    if settings.demo:
        status, note = "delivered", "Recorded in the demo transport system. Nothing left this computer."
    elif settings.order_webhook_url:
        try:
            status, note = "delivered", await order_webhook.deliver(order_id, payload)
        except httpx.HTTPError as exc:
            status, note = (
                "delivery_failed",
                f"The transport system did not accept this order. {_reason(exc)}",
            )
    async with session() as s:
        order = await owned(s, Order, order_id, user)
        order.status, order.delivery_note = status, note
        await s.flush()
        return _order(order)


@router.post("/orders/{order_id}/reject")
async def reject_order(order_id: str, user: CurrentUser) -> dict:
    async with session() as s:
        order = await owned(s, Order, order_id, user)
        if order.status not in ("needs_review", "ready", "delivery_failed"):
            raise HTTPException(409, "This order has already been decided.")
        order.status, order.decided_by = "rejected", user.name
        await s.flush()
        return _order(order)


@router.get("/orders/export")
async def export_orders(user: CurrentUser) -> Response:
    """Accepted orders as CSV, for systems without an API."""
    async with session() as s:
        found = await rows(
            s, Order, user, Order.status.in_(["accepted", "delivered"]), order=[Order.created_at], limit=5000
        )
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["order_id", "accepted_by", *FIELD_NAMES])
    for o in found:
        values = [o.fields.get(n, {}).get("value", "") for n in FIELD_NAMES]
        # Text from an outside email must not run as a formula when someone opens this in Excel.
        writer.writerow([o.id, o.decided_by, *(f"'{v}" if v[:1] in "=+-@\t" and v else v for v in values)])
    return Response(out.getvalue(), media_type="text/csv", headers=attachment("accepted-orders", "csv"))


# ── Context (memory) and connections ──────────────────────────────────────────


class MemoryIn(BaseModel):
    content: Text


@router.get("/context")
async def read_context(user: CurrentUser, request: Request) -> dict:
    current = await runs_service(request).read_memory(user)
    async with session() as s:
        history = await s.scalars(
            select(MemorySnapshot)
            .where(MemorySnapshot.user_id == user.id)
            .order_by(MemorySnapshot.id.desc())
            .limit(100)
        )
        versions = [dump(h, without=("user_id",)) for h in history]
    return {"current": current, "history": versions}


@router.put("/context/{namespace}")
async def write_context(namespace: str, body: MemoryIn, user: CurrentUser, request: Request) -> dict:
    if namespace not in NAMESPACE_TYPES:
        raise HTTPException(404)
    await runs_service(request).edit_memory(user, namespace, body.content, f"Edited by {user.name}")
    return await read_context(user, request)


@router.get("/connections")
async def list_connections(user: CurrentUser, request: Request) -> list[dict]:
    """What is connected. Names the settings that are missing, never their values."""
    st = get_settings()
    crm = get_crm()
    apps = {name: [t.name for t in tools] for name, tools in request.app.state.app_tools.items()}

    def item(name: str, use: str, connected: bool, detail: str, needs: list[str]) -> dict:
        return {
            "name": name,
            "use": use,
            "connected": connected,
            "simulated": st.demo and connected,
            "detail": detail,
            "needs": needs,
        }

    models = "Scripted replies" if st.demo else ", ".join(dict.fromkeys(MODELS.values()))
    return [
        item(
            "Language models", "Planning, research, writing", st.demo or bool(st.ovh_key), models, ["OVH_KEY"]
        ),
        item(
            "Company documents",
            "Search your own files and past reports",
            st.demo or st.has_documents,
            f"{len(demo.DOCUMENTS)} invented documents" if st.demo else "Supabase",
            ["SUPABASE_URL", "SUPABASE_SERVICE_KEY", "OVH_KEY"],
        ),
        item(
            "Web research",
            "Market, competitor, and regulation research",
            bool(st.tavily_api_key) and not st.demo,
            "Tavily",
            ["TAVILY_API_KEY"],
        ),
        item(
            "CRM",
            "Import clients and contacts, add notes",
            crm is not None,
            crm.name if crm else "HubSpot",
            ["HUBSPOT_ACCESS_TOKEN"],
        ),
        item(
            "Transport system",
            "Receives accepted orders",
            st.demo or bool(st.order_webhook_url),
            "Demo transport system" if st.demo else "Signed webhook",
            ["ORDER_WEBHOOK_URL", "ORDER_WEBHOOK_SECRET"],
        ),
        item("Email", "Send approved drafts", st.has_smtp, "Your mail server", ["SMTP_HOST", "SMTP_FROM"]),
        item(
            "Other apps",
            "Extra research tools over MCP",
            bool(apps),
            "; ".join(f"{name}: {', '.join(tools)}" for name, tools in apps.items()) or "Any MCP server",
            ["mcp_servers.json"],
        ),
    ]
