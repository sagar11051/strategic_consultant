"""
Questions about the workspace's own records.

The model only sees records from this workspace, each with a label. It must name the records behind
every point, and this module drops any point that names none. What a person reads can therefore always
be opened and checked, together with the date it was last updated.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from strategic_analyst.llm import get_llm
from strategic_analyst.prompts import ASK_PROMPT
from strategic_analyst.schemas import WorkspaceAnswer
from strategic_analyst.settings import get_settings
from strategic_analyst.workspace.db import session
from strategic_analyst.workspace.models import (
    Activity,
    Client,
    Commitment,
    Decision,
    Order,
    Project,
    Report,
)
from strategic_analyst.workspace.priorities import Board, load_board, risks

logger = logging.getLogger(__name__)

SHOWN = 60  # records the model reads for one question
WAIT = 20  # seconds before a call is given up and made again: most take five, and some never return
_PER_KIND = 400
_TEXT = 1500  # characters of one record

KINDS = {
    "client": "Clients",
    "project": "Projects",
    "decision": "Decisions",
    "commitment": "Commitments",
    "note": "Notes and emails",
    "order": "Orders",
    "report": "Reports",
    "document": "Documents",
}
MODELS = {
    "client": Client,
    "project": Project,
    "decision": Decision,
    "commitment": Commitment,
    "note": Activity,
    "order": Order,
    "report": Report,
}
_DETAILS = "\nFields: "  # what follows is for the model, not for the short extract a person sees
_COMMON = set(
    "a an and any are about as at be been by did do does for from had has have how i in is it its me my of on or "
    "our should so that the their them there they this to us was we were what when where which who why will with "
    "you your".split()
)


@dataclass(frozen=True)
class Record:
    kind: str
    id: str
    title: str
    text: str
    link: str
    updated_at: datetime | None
    client: str = ""
    open: bool = False  # still in play: always worth a place in front of the model
    role: str = ""  # added to the kind in the heading

    def heading(self, label: str) -> str:
        when = f"updated {self.updated_at.date().isoformat()}" if self.updated_at else "date unknown"
        return " | ".join(filter(None, [f"[{label}] {self.kind}{self.role}", self.client, self.title, when]))


def _day(when: date | None) -> str:
    return f"{when.day} {when:%B %Y}" if when else "no date"


async def gather(s: AsyncSession, workspace_id: str, board: Board) -> list[Record]:
    """Every record in the workspace, as text."""

    async def latest(model: Any, by: Any) -> list[Any]:
        query = select(model).where(model.workspace_id == workspace_id).order_by(by.desc())
        return list(await s.scalars(query.limit(_PER_KIND)))

    names = {c.id: c.name for c in board.clients}
    records: list[Record] = []
    for c in board.clients:
        about = ", ".join(filter(None, [c.industry, c.location])) or "No details recorded"
        text = f"{about}. Stage: {c.stage}. {c.summary} Next step: {c.next_step or 'none recorded'}."
        records.append(
            Record("client", c.id, c.name, text, f"/clients/{c.id}", c.updated_at, c.name, open=True)
        )
    for p in await latest(Project, Project.updated_at):
        text = f"Status: {p.status}. Due: {_day(p.due_on)}. Goal: {p.goal} Next step: {p.next_step}"
        live = p.status in ("proposed", "active")
        records.append(
            Record(
                "project",
                p.id,
                p.name,
                text,
                f"/clients/{p.client_id}",
                p.updated_at,
                names[p.client_id],
                live,
            )
        )
    for d in await latest(Decision, Decision.decided_on):
        text = f"Decided {_day(d.decided_on)} by {d.decided_by or 'someone'}. Reason: {d.reason or 'not recorded'}"
        if d.review_on:
            text += f" Review on {_day(d.review_on)}."
        if d.status == "replaced":
            text += " No longer in force."
        client = names.get(d.client_id or "", "")
        records.append(
            Record(
                "decision",
                d.id,
                d.statement,
                text,
                f"/decisions#{d.id}",
                d.updated_at,
                client,
                d.status == "standing",
            )
        )
    for c in await latest(Commitment, Commitment.updated_at):
        if c.status == "dropped":
            continue
        client = names.get(c.client_id or "", "")
        who = "We promised this" if c.owner == "us" else f"{c.owner_name or 'The client'} promised us this"
        text = f"{who}. Due: {_day(c.due_on)}. Status: {c.status}."
        link = f"/clients/{c.client_id}" if c.client_id else "/commitments"
        records.append(
            Record(
                "commitment",
                c.id,
                c.statement,
                text,
                link,
                c.updated_at,
                client,
                c.status in ("open", "suggested"),
                " made by us" if c.owner == "us" else " made by the client",
            )
        )
    for a in await latest(Activity, Activity.created_at):
        if a.kind not in ("note", "email", "crm"):
            continue
        title = f"{'Email' if a.kind == 'email' else 'Note'} by {a.author or 'someone'}"
        records.append(
            Record("note", a.id, title, a.body, f"/clients/{a.client_id}", a.created_at, names[a.client_id])
        )
    for o in await latest(Order, Order.updated_at):
        # Only the checked fields: the email itself was written outside the company.
        fields = "; ".join(
            f"{k.replace('_', ' ')}: {v['value'][:120]}" for k, v in o.fields.items() if v.get("value")
        )
        held = " ".join(i["message"] for i in o.issues)
        status = {"needs_review": "held for a person", "ready": "checked, waiting to be accepted"}.get(
            o.status, o.status.replace("_", " ")
        )
        text = f"Status: {status}. {f'Problems found: {held}' if held else ''}{_DETAILS}{fields}"
        records.append(
            Record(
                "order",
                o.id,
                o.source_name,
                text,
                f"/orders/{o.id}",
                o.updated_at,
                o.fields.get("customer", {}).get("value", ""),
                o.status in ("needs_review", "ready", "delivery_failed"),
            )
        )
    for r in await latest(Report, Report.created_at):
        records.append(
            Record(
                "report",
                r.id,
                r.title,
                f"{r.summary}\n{r.content}",
                f"/reports/{r.id}",
                r.created_at,
                names.get(r.client_id or "", ""),
            )
        )
    return records


async def find_documents(question: str) -> tuple[list[Record], str]:
    """Matching passages from the company's documents, and what to say if they could not be searched."""
    if get_settings().demo:
        from strategic_analyst.demo.search import find

        return [
            Record(
                "document", d["slug"], d["title"], d["content"], f"/documents/{d['slug']}", d["updated_at"]
            )
            for d in find(question, 4)
        ], ""
    if not get_settings().has_documents:
        return [], ""
    from strategic_analyst.tools.rag_tool import hybrid_rows

    try:
        rows = await hybrid_rows(question, 6)
    except Exception:
        logger.exception("Documents could not be searched")
        return [], "Company documents could not be searched just now, so this answer leaves them out."
    return [
        Record(
            "document",
            f"{row['document_title']}:{row.get('page_number') or i}"[:200],
            row["document_title"] + (f", page {row['page_number']}" if row.get("page_number") else ""),
            row["content"],
            "",
            None,
        )
        for i, row in enumerate(rows)
    ], ""


def _words(text: str) -> set[str]:
    found = {w.strip(".,;:?!“”\"'()’").removesuffix("'s").removesuffix("’s") for w in text.casefold().split()}
    return {w for w in found if len(w) > 1} - _COMMON


def choose(question: str, records: list[Record], limit: int = SHOWN) -> list[Record]:
    """The records worth reading for this question: shared words first, then open work, then the newest."""
    asked = _words(question)
    if len(records) <= limit:
        return records
    seen = [(r, _words(f"{r.kind} {r.client} {r.title} {r.text}")) for r in records]
    rarity = {w: 1 / (1 + sum(w in words for _, words in seen)) for w in asked}
    oldest = datetime.min.replace(tzinfo=UTC)

    def worth(item: tuple[Record, set[str]]) -> tuple:
        record, words = item
        return (sum(rarity[w] for w in asked & words), record.open, record.updated_at or oldest)

    return [r for r, _ in sorted(seen, key=worth, reverse=True)[:limit]]


def _source(record: Record) -> dict[str, Any]:
    data = asdict(record)
    text = " ".join(record.text.partition(_DETAILS)[0].split())
    updated = record.updated_at.isoformat() if record.updated_at else None
    del data["open"], data["role"]
    return data | {"text": text[:280] + ("…" if len(text) > 280 else ""), "updated_at": updated}


async def answer_question(workspace_id: str, company: str, question: str) -> dict[str, Any]:
    """The answer as it is stored and shown. The database is not held while the model works."""
    today = date.today()
    async with session() as s:
        board = await load_board(s, workspace_id)
        records = await gather(s, workspace_id, board)
    documents, note = await find_documents(question)
    records += documents
    shown = dict(enumerate(choose(question, records), 1))
    # The home screen's own flags, so a question about risk gets the same answer as the page.
    flags = {r["record"]: r["text"] for group in risks(board, today) for r in group["reasons"] if r["record"]}
    text = "\n\n".join(
        f"{r.heading(f'R{number}')}\n{r.text[:_TEXT].strip()}"
        + (f"\nFlagged as a risk today: {flags[r.id]}" if r.id in flags else "")
        for number, r in shown.items()
    )
    system = ASK_PROMPT.format(
        today=f"{today:%A} {today.isoformat()}", company=company, records=text or "None yet."
    )
    model = get_llm("utility", temperature=0.0).with_structured_output(WorkspaceAnswer)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    try:
        result: WorkspaceAnswer = await asyncio.wait_for(model.ainvoke(messages), WAIT)
    except TimeoutError:
        result = await asyncio.wait_for(model.ainvoke(messages), WAIT)
    return {**checked(result, shown), "read": len(shown), "of": len(records), "note": note}


_NUMBERS = re.compile(r"\s*[(\[](?:records?\s+)?R\d+(?:\s*(?:,|and|–|-)\s*R?\d+)*[)\]]", re.I)


def _plain(text: str) -> str:
    """Without record numbers. They mean nothing to the reader, who gets links instead."""
    return _NUMBERS.sub("", text).strip()


def checked(result: WorkspaceAnswer, shown: dict[int, Record]) -> dict[str, Any]:
    """Keep the points that name a record the model was given, and list those records in reading order."""
    order: list[int] = []
    points = []
    for point in result.points:
        numbers = [n for n in dict.fromkeys(point.records) if n in shown]
        if not numbers or not point.text.strip():
            continue
        order += [n for n in numbers if n not in order]
        points.append({"text": _plain(point.text), "sources": [order.index(n) for n in numbers]})
    return {
        "found": bool(points),
        "answer": _plain(result.answer) if points else "",
        "points": points,
        "missing": _plain(result.missing),
        "unsupported": len(result.points) - len(points),
        "sources": [_source(shown[n]) for n in order],
    }


async def changed_since(s: AsyncSession, sources: list[dict[str, Any]]) -> set[str]:
    """Ids of the records behind an answer that have been edited, or removed, since it was given."""
    changed = set()
    for kind, model in MODELS.items():
        then = {x["id"]: x["updated_at"] for x in sources if x["kind"] == kind}
        if not then:
            continue
        stamp = getattr(model, "updated_at", model.created_at)
        now = dict((await s.execute(select(model.id, stamp).where(model.id.in_(then)))).all())
        changed |= {i for i, at in then.items() if i not in now or now[i] != datetime.fromisoformat(at)}
    return changed


def scope(records: list[Record]) -> list[dict[str, Any]]:
    """What the answers can draw on, and how fresh it is. A `count` of None means it is only searched."""
    dates: dict[str, list[datetime | None]] = {}
    for r in records:
        dates.setdefault(r.kind, []).append(r.updated_at)
    if get_settings().demo:
        from strategic_analyst.demo.search import documents

        dates["document"] = [d["updated_at"] for d in documents()]
    found = [
        {
            "kind": kind,
            "label": label,
            "count": len(dates[kind]),
            "latest": max((d for d in dates[kind] if d), default=None),
        }
        for kind, label in KINDS.items()
        if kind in dates
    ]
    if get_settings().has_documents and not get_settings().demo:
        found.append({"kind": "document", "label": KINDS["document"], "count": None, "latest": None})
    return found


def examples(board: Board) -> list[str]:
    """Questions this workspace can answer, so nobody starts from a blank box."""
    found = []
    if board.commitments:
        found.append("What have we promised clients, and what is late?")
    if board.projects:
        found.append("Which projects are at risk, and why?")
    if decided := next((d for d in board.decisions if d.client), None):
        found.append(f"What have we decided about {decided.client.name}, and why?")
    if any(o.issues for o in board.orders):
        found.append("What is holding up our orders?")
    if active := max(
        (c for c in board.clients if c.id in board.last_contact),
        key=lambda c: board.last_contact[c.id],
        default=None,
    ):
        found.append(f"What is the latest with {active.name}?")
    return found
