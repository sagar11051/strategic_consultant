"""
What to do next, what is at risk, and what falls due, for the home screen.

Fixed rules on the workspace's own records. No model is involved, so the same records always give the
same order, and each item can say why it is there.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from strategic_analyst.workspace.models import (
    Activity,
    Client,
    Commitment,
    Decision,
    Draft,
    Order,
    Project,
    Run,
)

HORIZON = 14  # days shown in the calendar, and how far ahead a project counts as close
QUIET_DAYS = 21  # a live client nobody has written to or about for this long
ORDER_LEAD = 7  # an order should be settled this many days before pickup
LIVE_STAGES = ("proposal", "pilot", "active")

_GATES = {
    "plan": "Check the research plan",
    "discoveries": "Check the research findings",
    "report": "Check the report",
}


@dataclass
class Board:
    """The open records that the home screen and the Ask page both look at."""

    clients: list[Client] = field(default_factory=list)
    projects: list[Project] = field(default_factory=list)
    commitments: list[Commitment] = field(default_factory=list)  # open and suggested
    decisions: list[Decision] = field(default_factory=list)  # standing
    orders: list[Order] = field(default_factory=list)  # not yet decided
    drafts: list[Draft] = field(default_factory=list)  # not yet approved
    runs: list[Run] = field(default_factory=list)  # waiting for a person
    last_contact: dict[str, datetime] = field(default_factory=dict)  # by client id


async def load_board(s: AsyncSession, workspace_id: str) -> Board:
    async def every(model: Any, *where: Any, order: Any) -> list[Any]:
        return list(
            await s.scalars(select(model).where(model.workspace_id == workspace_id, *where).order_by(*order))
        )

    contact = await s.execute(
        select(Activity.client_id, func.max(Activity.created_at))
        .where(Activity.workspace_id == workspace_id, Activity.kind.in_(["note", "email", "crm"]))
        .group_by(Activity.client_id)
    )
    return Board(
        clients=await every(Client, order=[Client.name]),
        projects=await every(
            Project,
            Project.status.in_(["proposed", "active"]),
            order=[Project.due_on.is_(None), Project.due_on],
        ),
        commitments=await every(
            Commitment,
            Commitment.status.in_(["open", "suggested"]),
            order=[Commitment.due_on.is_(None), Commitment.due_on, Commitment.created_at],
        ),
        decisions=await every(
            Decision, Decision.status == "standing", order=[Decision.decided_on.desc(), Decision.id]
        ),
        orders=await every(
            Order,
            Order.status.in_(["needs_review", "ready", "delivery_failed"]),
            order=[Order.created_at],
        ),
        drafts=await every(Draft, Draft.status == "draft", order=[Draft.created_at]),
        runs=await every(Run, Run.status == "awaiting_review", order=[Run.updated_at]),
        last_contact=dict(contact.all()),
    )


# ── Wording ───────────────────────────────────────────────────────────────────


def day_label(when: date, today: date) -> str:
    """'yesterday', 'in 3 days', or '6 January'."""
    days = (when - today).days
    if days in (-1, 0, 1):
        return {-1: "yesterday", 0: "today", 1: "tomorrow"}[days]
    if -HORIZON <= days < 0:
        return f"{-days} days ago"
    return f"in {days} days" if 0 < days <= HORIZON else f"{when.day} {when:%B}"


def _owed(c: Commitment) -> str:
    client = c.client.name if c.client else ""
    if c.owner == "us":
        return f"promised to {client}" if client else "promised"
    who = c.owner_name or client or "them"
    return f"owed by {who}" + (f", {client}" if c.owner_name and client else "")


def _sentence(text: str) -> str:
    text = text.strip()
    return text[:1].upper() + text[1:] + ("" if text.endswith((".", "?", "!")) else ".")


def order_date(order: Order, field_name: str) -> date | None:
    try:
        return date.fromisoformat(order.fields.get(field_name, {}).get("value", ""))
    except ValueError:
        return None


def pickup_date(order: Order) -> date | None:
    return order_date(order, "pickup_date")


def customer(order: Order) -> str:
    return order.fields.get("customer", {}).get("value", "")


def _link(client_id: str | None, otherwise: str) -> str:
    return f"/clients/{client_id}" if client_id else otherwise


# ── Risks ─────────────────────────────────────────────────────────────────────


def risks(board: Board, today: date) -> list[dict]:
    """Grouped by client, worst first. `records` says which rows set it off."""
    groups: dict[str, dict] = {}

    def flag(client: str, client_id: str | None, high: bool, reason: str, link: str, record: str) -> None:
        group = groups.setdefault(
            client, {"client_name": client, "client_id": client_id, "level": "watch", "reasons": []}
        )
        group["client_id"] = group["client_id"] or client_id
        if high:
            group["level"] = "high"
        group["reasons"].append({"text": reason, "link": link, "record": record, "high": high})

    ours = "Your company"
    known = {c.name.casefold(): c.id for c in board.clients}
    for c in board.commitments:
        if c.status == "open" and c.due_on and c.due_on < today:
            name = c.client.name if c.client else ours
            whose = "Your promise" if c.owner == "us" else f"A promise from {c.owner_name or name}"
            reason = f"{whose} was due {day_label(c.due_on, today)}: “{c.statement}”."
            flag(name, c.client_id, c.owner == "us", reason, _link(c.client_id, "/commitments"), c.id)
    for p in board.projects:
        if not p.due_on:
            continue
        link = f"/clients/{p.client_id}"
        if p.due_on < today:
            reason = f"The project “{p.name}” was due {day_label(p.due_on, today)}."
            flag(p.client.name, p.client_id, True, reason, link, p.id)
        elif p.status == "proposed" and (p.due_on - today).days <= HORIZON:
            reason = f"The project “{p.name}” is due {day_label(p.due_on, today)} and not agreed yet."
            flag(p.client.name, p.client_id, False, reason, link, p.id)
    for o in board.orders:
        pickup = pickup_date(o)
        if o.status == "delivery_failed":
            reason, high = f"The order “{o.source_name}” did not reach the transport system.", True
        elif pickup and any(i["level"] == "block" for i in o.issues):
            days = (pickup - today).days
            if days > HORIZON:
                continue
            reason = f"The order “{o.source_name}” is held, and pickup is {day_label(pickup, today)}."
            high = days <= 3
        else:
            continue
        name = customer(o) or ours
        flag(name, known.get(name.casefold()), high, reason, f"/orders/{o.id}", o.id)
    for client in board.clients:
        seen = board.last_contact.get(client.id, client.created_at)
        days = (today - seen.astimezone().date()).days
        if client.stage in LIVE_STAGES and days >= QUIET_DAYS:
            reason = f"No note or email for {days} days, at the {client.stage} stage."
            flag(client.name, client.id, False, reason, f"/clients/{client.id}", client.id)

    return sorted(groups.values(), key=lambda g: (g["level"] != "high", -len(g["reasons"]), g["client_name"]))


# ── Next steps ────────────────────────────────────────────────────────────────


def next_steps(board: Board, today: date) -> list[dict]:
    """
    Sorted by the date each one starts to matter. `waiting` marks work that is stopped until a person
    decides, which the page shows in yellow.
    """
    steps: list[dict] = []

    def add(by: date, what: str, title: str, why: str, link: str, *, waiting: bool = False) -> None:
        steps.append(
            {"by": by, "what": what, "title": title, "why": _sentence(why), "link": link, "waiting": waiting}
        )

    promises = [c for c in board.commitments if c.status == "open"]
    ours_by_client: dict[str, Commitment] = {}
    for c in promises:  # already in due order
        if c.owner == "us" and c.client_id and c.due_on:
            ours_by_client.setdefault(c.client_id, c)

    for r in board.runs:
        title = _GATES.get((r.gate or {}).get("kind", ""), "Check the research")
        add(today, "Research", title, f"The agents have paused. {r.query}", f"/research/{r.id}", waiting=True)

    for o in board.orders:
        pickup = pickup_date(o)
        by = max(today, pickup - timedelta(days=ORDER_LEAD)) if pickup else today
        when = f" Pickup is {day_label(pickup, today)}." if pickup else ""
        if o.status == "ready":
            title, why = f"Accept “{o.source_name}”", f"All checks passed.{when}"
        elif o.status == "delivery_failed":
            title, why, by = f"Send “{o.source_name}” again", o.delivery_note, today
        else:
            messages = [i["message"].rstrip(".") + "." for i in o.issues]
            more = f" And {len(messages) - 1} more." if len(messages) > 1 else ""
            title, why = f"Fix “{o.source_name}”", (messages[0] if messages else "") + more + when
        add(by, "Order", title, why, f"/orders/{o.id}", waiting=True)

    answered = set()
    for d in board.drafts:
        name = d.client.name if d.client else d.to_email
        promise = ours_by_client.get(d.client_id or "")
        if promise and promise.due_on <= today + timedelta(days=2):
            answered.add(promise.id)
            why = f"You owe {name}: “{promise.statement}”, due {day_label(promise.due_on, today)}."
            add(promise.due_on, "Email", f"Check the email to {name}", why, f"/drafts/{d.id}", waiting=True)
        else:
            why = f"A draft is ready: “{d.subject}”"
            add(
                today + timedelta(days=1),
                "Email",
                f"Check the email to {name}",
                why,
                f"/drafts/{d.id}",
                waiting=True,
            )

    for c in promises:
        if not c.due_on or c.id in answered or (c.due_on - today).days > 7:
            continue
        link = _link(c.client_id, "/commitments")
        why = f"{_owed(c)}, due {day_label(c.due_on, today)}"
        if c.owner == "us":
            add(c.due_on, "Promise", c.statement, why, link)
        elif c.due_on < today:
            add(c.due_on, "Promise", f"Remind {c.owner_name or c.client.name}: {c.statement}", why, link)

    suggested = [c for c in board.commitments if c.status == "suggested"]
    if suggested:
        count = f"{len(suggested)} promise" + ("s" if len(suggested) > 1 else "")
        why = "; ".join(c.statement for c in suggested)
        add(
            today + timedelta(days=1),
            "Notes",
            f"Confirm {count} found in your notes",
            why,
            "/commitments",
            waiting=True,
        )

    for d in board.decisions:
        if d.review_on and d.review_on <= today:
            why = f"Decided {day_label(d.decided_on, today)}, set for review {day_label(d.review_on, today)}"
            add(
                max(d.review_on, today - timedelta(days=1)),
                "Decision",
                f"Review: {d.statement}",
                why,
                "/decisions",
                waiting=True,
            )

    for p in board.projects:
        if p.due_on and p.next_step and 0 <= (p.due_on - today).days <= HORIZON:
            # A next step that is itself a decision is what the research agents are for.
            research = p.next_step.lower().startswith("decide")
            add(
                max(today, p.due_on - timedelta(days=5)),
                "Project",
                p.next_step,
                f"Next step on “{p.name}”, due {day_label(p.due_on, today)}",
                f"/research?client={p.client_id}" if research else f"/clients/{p.client_id}",
            )

    return sorted(steps, key=lambda x: (x["by"], not x["waiting"], x["title"]))


# ── Calendar ──────────────────────────────────────────────────────────────────


def calendar(board: Board, today: date) -> list[dict]:
    """
    Everything dated in the next two weeks, one entry per day that has something. An order also has the
    day it should arrive in `until`, which can be later than the two weeks.
    """
    days: dict[date, list[dict]] = {}
    known = {c.name.casefold(): c.id for c in board.clients}

    def put(
        when: date | None, kind: str, text: str, link: str, client: str = "", until: date | None = None
    ) -> None:
        if when and today <= when < today + timedelta(days=HORIZON):
            entry = {
                "kind": kind,
                "text": text,
                "link": link,
                "client_name": client,
                "client_id": known.get(client.casefold()),
                "until": until if until and until >= when else None,
            }
            days.setdefault(when, []).append(entry)

    for p in board.projects:
        put(p.due_on, "Project due", p.name, f"/clients/{p.client_id}", p.client.name)
    for c in board.commitments:
        if c.status == "open":
            kind = "You owe" if c.owner == "us" else "They owe"
            put(
                c.due_on,
                kind,
                c.statement,
                _link(c.client_id, "/commitments"),
                c.client.name if c.client else "",
            )
    for o in board.orders:
        put(
            pickup_date(o),
            "Pickup",
            o.source_name,
            f"/orders/{o.id}",
            customer(o),
            order_date(o, "delivery_date"),
        )
    for d in board.decisions:
        put(d.review_on, "Review", d.statement, "/decisions", d.client.name if d.client else "")
    return [{"date": when, "items": days[when]} for when in sorted(days)]
