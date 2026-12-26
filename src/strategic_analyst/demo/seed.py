"""Fills a fresh workspace with the invented demo company."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from strategic_analyst.demo import content
from strategic_analyst.intake.extract import extract_fields
from strategic_analyst.intake.rules import check_order, status_for
from strategic_analyst.server.auth import hash_password
from strategic_analyst.workspace.models import (
    Activity,
    Client,
    Commitment,
    Contact,
    Draft,
    MemorySnapshot,
    Order,
    Project,
    Report,
    User,
    Workspace,
)


def _ago(days: float) -> datetime:
    return datetime.now(UTC) - timedelta(days=days)


async def seed(s: AsyncSession) -> None:
    """Fill an empty database. Does nothing on a restart with the same one."""
    if await s.scalar(select(User.id).where(User.email == content.USER_EMAIL)):
        return
    today = date.today()

    def in_days(n: int) -> date:
        return today + timedelta(days=n)

    workspace = Workspace(name=content.COMPANY)
    s.add(workspace)
    await s.flush()
    w = workspace.id

    # Demo sign-in goes through its own endpoint, so nobody needs this password.
    user = User(
        workspace_id=w,
        email=content.USER_EMAIL,
        name=content.USER_NAME,
        role_title=content.USER_ROLE,
        password_hash=hash_password(),
    )
    tidewell = Client(
        workspace_id=w,
        name="Tidewell Homeware",
        domain="tidewell.example",
        industry="Homeware importer",
        location="Rotterdam, Netherlands",
        stage="active",
        crm_source="Demo CRM",
        crm_id="demo-1",
        summary="Ships glassware and kitchenware from Ningbo most weeks. Unhappy about late arrivals.",
        next_step="Send the proposal for a fixed weekly service",
        contacts=[
            Contact(name="Priya Raman", email="priya@tidewell.example", title="Operations lead", crm_id="p1")
        ],
    )
    brannock = Client(
        workspace_id=w,
        name="Brannock Cycles",
        domain="brannockcycles.example",
        industry="Bicycle maker",
        location="Ghent, Belgium",
        stage="pilot",
        crm_source="Demo CRM",
        crm_id="demo-2",
        summary="Trial of automatic booking intake: their order emails are read and checked before dispatch.",
        next_step="Review the first two weeks of the intake trial",
        contacts=[
            Contact(name="Jonas Brannock", email="jonas@brannockcycles.example", title="Owner", crm_id="p2")
        ],
    )
    oakmere = Client(
        workspace_id=w,
        name="Oakmere Cold Foods",
        domain="oakmere.example",
        industry="Frozen food distributor",
        location="Utrecht, Netherlands",
        stage="proposal",
        crm_source="Demo CRM",
        crm_id="demo-3",
        summary="Comparing forwarders for chilled road loads from Denmark.",
        next_step="Answer their question about temperature records",
        contacts=[
            Contact(name="Dan Okoro", email="dan@oakmere.example", title="Transport planner", crm_id="p3")
        ],
    )
    s.add_all([user, tidewell, brannock, oakmere])
    await s.flush()

    note = Activity(
        workspace_id=w,
        client_id=tidewell.id,
        kind="note",
        body=content.DISCOVERY_NOTE,
        author=content.USER_NAME,
        created_at=_ago(6),
    )
    report = Report(
        workspace_id=w,
        title=content.EARLIER_REPORT["title"],
        summary=content.EARLIER_REPORT["summary"],
        content=content.EARLIER_REPORT["content"],
        tags=content.EARLIER_REPORT["tags"],
        author=content.USER_NAME,
        created_at=_ago(19),
    )
    s.add_all([note, report])
    await s.flush()

    s.add_all(
        [
            Activity(
                workspace_id=w,
                client_id=brannock.id,
                kind="note",
                author=content.USER_NAME,
                created_at=_ago(12),
                body="Jonas agreed to a four-week trial of booking intake. He wants every held order explained.",
            ),
            Activity(
                workspace_id=w,
                client_id=oakmere.id,
                kind="note",
                author=content.USER_NAME,
                created_at=_ago(3),
                body="Dan asked whether we can share temperature records for each load.",
            ),
            Project(
                workspace_id=w,
                client_id=tidewell.id,
                name="Fixed weekly service, Ningbo–Rotterdam",
                status="proposed",
                goal="Replace per-shipment LCL with a reserved container and a fixed arrival day.",
                next_step="Decide whether the volume supports it",
                due_on=in_days(9),
            ),
            Project(
                workspace_id=w,
                client_id=brannock.id,
                name="Booking intake trial",
                status="active",
                goal="Stop retyping booking emails, and catch errors before dispatch.",
                next_step="Clear today's held orders",
                due_on=in_days(16),
            ),
            Commitment(
                workspace_id=w,
                client_id=tidewell.id,
                statement="Send a proposal for a fixed weekly service",
                owner="us",
                due_on=in_days(3),
                source_id=note.id,
                quote="We will send a proposal for a fixed weekly service.",
            ),
            Commitment(
                workspace_id=w,
                client_id=oakmere.id,
                statement="Confirm whether temperature records can be shared",
                owner="us",
                due_on=in_days(-1),
            ),
            Commitment(
                workspace_id=w,
                client_id=brannock.id,
                statement="Send a list of regular pickup addresses",
                owner="them",
                owner_name="Jonas Brannock",
                due_on=in_days(5),
            ),
            Draft(
                workspace_id=w,
                client_id=oakmere.id,
                to_email="dan@oakmere.example",
                subject="Temperature records for your loads",
                goal="Answer Dan's question about temperature records",
                body="Hello Dan,\n\nYou asked whether we can share temperature records for each load. I am confirming "
                "with our road team what the trailers log and in what format.\n\nWould a file per delivery work for "
                "you, or do you need live readings?\n\nKind regards,\nMara Lind\nKestrel Quay Logistics",
            ),
            *(
                MemorySnapshot(
                    user_id=user.id, namespace=ns, content=text, reason="Demo profile", created_at=_ago(19)
                )
                for ns, text in content.MEMORY.items()
            ),
        ]
    )

    dates = {f"d{n}": f"{in_days(n).day} {in_days(n):%B %Y}" for n in (5, 7, 9, 10, 42, 45)}
    for i, (name, template) in enumerate(content.ORDERS):
        text = template.format(**dates)
        fields = await extract_fields(text)
        issues = check_order(fields, text, today=today)
        s.add(
            Order(
                workspace_id=w,
                source_name=name,
                source_text=text,
                fields=fields,
                issues=issues,
                status=status_for(issues),
                created_at=_ago(0.02 * (i + 1)),
            )
        )
