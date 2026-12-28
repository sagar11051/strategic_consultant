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
    Decision,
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
        updated_at=_ago(2),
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
        updated_at=_ago(5),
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
        updated_at=_ago(3),
        contacts=[
            Contact(name="Dan Okoro", email="dan@oakmere.example", title="Transport planner", crm_id="p3")
        ],
    )
    selby = Client(
        workspace_id=w,
        name="Selby Row Lighting",
        domain="selbyrow.example",
        industry="Lighting wholesaler",
        location="Antwerp, Belgium",
        stage="active",
        summary="Four or five part loads a month to shops in northern France.",
        next_step="Agree volumes for the first quarter",
        updated_at=_ago(26),
        contacts=[Contact(name="Noor Verhaege", email="noor@selbyrow.example", title="Warehouse manager")],
    )
    s.add_all([user, tidewell, brannock, oakmere, selby])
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

    def said(client: Client, days: float, body: str, kind: str = "note") -> Activity:
        return Activity(
            workspace_id=w,
            client_id=client.id,
            kind=kind,
            author=content.USER_NAME,
            created_at=_ago(days),
            body=body,
        )

    def decided(client: Client | None, days: int, statement: str, reason: str, review: int | None = None):
        return Decision(
            workspace_id=w,
            client_id=client.id if client else None,
            statement=statement,
            reason=reason,
            decided_by=content.USER_NAME,
            decided_on=in_days(-days),
            review_on=None if review is None else in_days(review),
            created_at=_ago(days),
            updated_at=_ago(days),
        )

    s.add_all(
        [
            said(
                selby, 26, "Noor expects the same volume in January and will confirm after their stock count."
            ),
            said(
                tidewell,
                19,
                "Priya called about two late arrivals in one month and asked what we can change.",
            ),
            said(
                brannock,
                12,
                "Jonas agreed to a four-week trial of booking intake. He wants every held order explained.",
            ),
            said(
                oakmere,
                10,
                "Dan is comparing us with two other forwarders. He decides once he has our quote.",
            ),
            said(
                brannock, 5, "Jonas asked for a short list of which orders were held in the trial, and why."
            ),
            said(oakmere, 3, "Dan asked whether we can share temperature records for each load."),
            said(
                tidewell,
                2,
                "Priya would like the fixed arrival day to be a Wednesday. They have most staff then.",
            ),
            decided(
                None,
                33,
                "Ask regular clients to book by email, not by phone",
                "A phone booking leaves nothing to check against when something goes wrong.",
                review=-2,
            ),
            decided(
                None,
                19,
                "Hold every order that fails a check until a person has looked",
                "In our sample of 50 bookings, a rule would have caught five of the six errors before dispatch.",
            ),
            decided(
                brannock,
                12,
                "Try booking intake with Brannock only, for four weeks",
                "One client's emails will show whether it works before others depend on it.",
                review=16,
            ),
            decided(
                oakmere,
                8,
                "Use our current road partner for chilled loads from Denmark",
                "One client's volume does not justify trailers of our own.",
            ),
            decided(
                tidewell,
                5,
                "Do not offer Tidewell a discount for late arrivals",
                "Price matters less to them than a fixed arrival day, and a discount leaves the cause in place.",
            ),
            Project(
                workspace_id=w,
                client_id=tidewell.id,
                name="Fixed weekly service, Ningbo–Rotterdam",
                status="proposed",
                goal="Replace per-shipment LCL with a reserved container and a fixed arrival day.",
                next_step="Decide whether the volume supports it",
                due_on=in_days(9),
                updated_at=_ago(6),
            ),
            Project(
                workspace_id=w,
                client_id=brannock.id,
                name="Booking intake trial",
                status="active",
                goal="Stop retyping booking emails, and catch errors before dispatch.",
                next_step="Clear today's held orders",
                due_on=in_days(16),
                updated_at=_ago(5),
            ),
            Project(
                workspace_id=w,
                client_id=oakmere.id,
                name="Chilled road service, Aalborg–Utrecht",
                status="proposed",
                goal="Weekly chilled loads, with a temperature file for each delivery.",
                next_step="Confirm the temperature records, then send the quote",
                due_on=in_days(4),
                updated_at=_ago(8),
            ),
            Commitment(
                workspace_id=w,
                client_id=tidewell.id,
                statement="Send a proposal for a fixed weekly service",
                owner="us",
                due_on=in_days(3),
                source_id=note.id,
                quote="We will send a proposal for a fixed weekly service.",
                updated_at=_ago(6),
            ),
            Commitment(
                workspace_id=w,
                client_id=oakmere.id,
                statement="Confirm whether temperature records can be shared",
                owner="us",
                due_on=in_days(-1),
                updated_at=_ago(3),
            ),
            Commitment(
                workspace_id=w,
                client_id=brannock.id,
                statement="Send the list of orders held in the trial",
                owner="us",
                due_on=in_days(2),
                updated_at=_ago(5),
            ),
            Commitment(
                workspace_id=w,
                client_id=brannock.id,
                statement="Send a list of regular pickup addresses",
                owner="them",
                owner_name="Jonas Brannock",
                due_on=in_days(5),
                updated_at=_ago(12),
            ),
            Commitment(
                workspace_id=w,
                client_id=tidewell.id,
                statement="Send last quarter's shipment log to Priya",
                owner="us",
                due_on=in_days(-4),
                status="done",
                updated_at=_ago(5),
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
