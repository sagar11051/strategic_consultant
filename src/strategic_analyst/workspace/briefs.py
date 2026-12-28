"""Plain-text client briefs: what planners, research agents, and email drafts know about a client."""

from __future__ import annotations

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from strategic_analyst.workspace.db import session
from strategic_analyst.workspace.models import Activity, Client, Commitment, Decision, Project


async def client_brief(s: AsyncSession, client: Client) -> str:
    commitments = await s.scalars(
        select(Commitment).where(Commitment.client_id == client.id, Commitment.status == "open")
    )
    projects = await s.scalars(select(Project).where(Project.client_id == client.id))
    decisions = await s.scalars(
        select(Decision)
        .where(Decision.client_id == client.id, Decision.status == "standing")
        .order_by(Decision.decided_on.desc())
        .limit(10)
    )
    notes = await s.scalars(
        select(Activity)
        .where(Activity.client_id == client.id, Activity.kind.in_(["note", "email"]))
        .order_by(Activity.created_at.desc())
        .limit(6)
    )
    facts = [client.industry, client.location, client.domain]
    lines = [f"CLIENT: {client.name}", f"Stage: {client.stage}"]
    if any(facts):
        lines.append("About: " + ", ".join(f for f in facts if f))
    if client.summary:
        lines.append(f"Summary: {client.summary}")
    if client.next_step:
        lines.append(f"Next step: {client.next_step}")
    for c in client.contacts:
        lines.append(f"Contact: {c.name}" + (f", {c.title}" if c.title else ""))
    for p in projects:
        lines.append(f"Project ({p.status}): {p.name}. {p.goal}")
    for c in commitments:
        who = "We owe them" if c.owner == "us" else "They owe us"
        lines.append(f"{who}: {c.statement}" + (f" (due {c.due_on.isoformat()})" if c.due_on else ""))
    for d in decisions:
        reason = f" Reason: {d.reason}" if d.reason else ""
        lines.append(f"Decided {d.decided_on.isoformat()}: {d.statement}.{reason}")
    for n in notes:
        lines.append(f"Note from {n.created_at.date().isoformat()}: {n.body[:2500]}")
    return "\n".join(lines)


async def find_client_briefs(workspace_id: str, query: str, limit: int = 3) -> list[str]:
    async with session() as s:
        words = [w for w in query.replace("%", " ").replace("_", " ").split() if len(w) > 2] or [query]
        clients = await s.scalars(
            select(Client)
            .where(
                Client.workspace_id == workspace_id,
                or_(
                    *(
                        col.icontains(w)
                        for w in words
                        for col in (Client.name, Client.domain, Client.industry)
                    )
                ),
            )
            .options(selectinload(Client.contacts))
            .limit(limit)
        )
        return [await client_brief(s, c) for c in clients]
