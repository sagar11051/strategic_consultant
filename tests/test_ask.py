"""Answers from the workspace's own records, and the home screen's rules."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import pytest

from strategic_analyst.demo import content
from strategic_analyst.demo.model import DemoChatModel
from strategic_analyst.reports.blocks import link_citations, parse, split_sources
from strategic_analyst.schemas import WorkspaceAnswer
from strategic_analyst.workspace.ask import Record, checked, choose
from strategic_analyst.workspace.models import Client, Commitment, Decision, Draft, Order, Project, now
from strategic_analyst.workspace.priorities import Board, calendar, day_label, next_steps, risks

TODAY = date(2027, 3, 10)


async def ask(api, question: str) -> dict:
    created = await api.post("/api/ask", json={"question": question})
    assert created.status_code == 201, created.text
    return (await api.get(f"/api/ask/{created.json()['id']}")).json()


# ── Ask ──────────────────────────────────────────────────────────────────────


async def test_every_example_is_answered_with_records_that_open(api):
    page = (await api.get("/api/ask")).json()
    assert len(page["examples"]) == 5
    for question in page["examples"]:
        found = await ask(api, question)
        assert found["found"] and found["answer"], question
        for point in found["points"]:
            assert point["sources"], point
        for source in found["sources"]:
            assert source["link"].startswith("/") and source["updated_at"], source
            assert not source["changed"]


async def test_a_question_the_records_do_not_cover_gets_no_answer(api):
    found = await ask(api, (await api.get("/api/ask")).json()["unanswerable"])
    assert (found["found"], found["answer"], found["points"], found["sources"]) == (False, "", [], [])
    assert found["missing"]


async def test_the_answer_follows_the_records(api):
    question = "What have we promised clients, and what is late?"
    before = await ask(api, question)
    late = next(x for x in before["sources"] if "temperature" in x["title"])
    await api.patch(f"/api/commitments/{late['id']}", json={"status": "done"})

    after = await ask(api, question)
    assert late["id"] not in [x["id"] for x in after["sources"]] and "none is late" in after["answer"]
    # The earlier answer stays as it was given, and says which record has moved on.
    old = (await api.get(f"/api/ask/{before['id']}")).json()
    assert [x["id"] for x in old["sources"] if x["changed"]] == [late["id"]]


async def test_points_without_a_real_record_are_dropped(api, monkeypatch):
    reply = {
        "answer": "They agreed to pay double (R1).",
        "points": [
            {"text": "Stated in a record (R1, R2).", "records": [1, 1, 9999]},
            {"text": "Made up.", "records": [9999]},
            {"text": "Also made up.", "records": []},
        ],
        "missing": "",
    }
    monkeypatch.setattr(DemoChatModel, "_WorkspaceAnswer", lambda *_: reply)
    found = await ask(api, "What did they agree to?")
    assert [p["text"] for p in found["points"]] == ["Stated in a record."]
    assert (found["answer"], len(found["sources"]), found["unsupported"]) == (
        "They agreed to pay double.",
        1,
        2,
    )

    reply["points"] = reply["points"][1:]
    found = await ask(api, "What did they agree to?")
    assert (found["found"], found["answer"]) == (False, "")


def test_figures_in_brackets_are_kept():
    record = Record("note", "a", "Note", "", "/x", now())
    reply = {
        "answer": "Cut-off (8), customs (2) [R1].",
        "points": [{"text": "x", "records": [1]}],
        "missing": "",
    }
    assert checked(WorkspaceAnswer(**reply), {1: record})["answer"] == "Cut-off (8), customs (2)."


async def test_a_model_failure_saves_nothing(api, monkeypatch):
    monkeypatch.setattr(DemoChatModel, "_WorkspaceAnswer", lambda *_: 1 / 0)
    response = await api.post("/api/ask", json={"question": "What is late?"})
    assert (response.status_code, "Try again" in response.json()["detail"]) == (502, True)
    assert (await api.get("/api/ask")).json()["recent"] == []


async def test_a_call_that_never_returns_is_made_once_more(api, monkeypatch):
    calls = []
    reply = DemoChatModel.ainvoke

    async def hangs_once(self, messages, *args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            await asyncio.sleep(60)
        return await reply(self, messages, *args, **kwargs)

    monkeypatch.setattr("strategic_analyst.workspace.ask.WAIT", 0.05)
    monkeypatch.setattr(DemoChatModel, "ainvoke", hangs_once)
    assert (await ask(api, "Which projects are at risk, and why?"))["found"]
    assert len(calls) == 2


async def test_the_booking_email_itself_never_reaches_the_model(api, monkeypatch):
    seen = []
    monkeypatch.setattr(
        DemoChatModel,
        "_WorkspaceAnswer",
        lambda _, system, last: seen.append(system) or {"answer": "", "points": [], "missing": ""},
    )
    await ask(api, "What is holding up our orders?")
    assert "BC-2291" in seen[0] and "Please book the following" not in seen[0]


def test_the_best_matching_records_are_read_first():
    filler = [Record("note", f"n{i}", "Note", f"Nothing much, day {i}", "/x", now()) for i in range(100)]
    wanted = Record("note", "w", "Note", "Storage in Hamburg costs EUR 4", "/x", now() - timedelta(days=400))
    chosen = choose("What does storage in Hamburg cost?", [*filler, wanted], 10)
    assert len(chosen) == 10 and chosen[0].id == "w"


# ── Decisions, documents, sources ────────────────────────────────────────────


async def test_a_decision_is_recorded_and_replaced(api):
    client = next(c for c in (await api.get("/api/clients")).json() if c["name"] == "Brannock Cycles")
    body = {
        "statement": "Move Brannock to monthly billing",
        "reason": "They asked",
        "client_id": client["id"],
    }
    made = (await api.post("/api/decisions", json=body)).json()
    assert (made["decided_by"], made["decided_on"]) == (content.USER_NAME, date.today().isoformat())
    assert made["id"] in [
        d["id"] for d in (await api.get(f"/api/clients/{client['id']}")).json()["decisions"]
    ]
    assert "monthly billing" in str((await ask(api, "What did we decide about Brannock?"))["points"])

    await api.patch(f"/api/decisions/{made['id']}", json={"status": "replaced"})
    assert "monthly billing" not in str((await ask(api, "What did we decide about Brannock?"))["points"])


async def test_report_sources_open_and_citations_point_at_them(app, api):
    report = (await api.get("/api/reports")).json()[0]
    page = (await api.get(f"/api/reports/{report['id']}")).json()
    assert [s["kind"] for s in page["sources"]] == ["Sample document"] * 2
    for source in page["sources"]:
        document = await api.get(f"/api{source['href']}")
        assert document.status_code == 200 and document.json()["title"] == source["name"]
    assert "Sources" not in [b["children"][0]["text"] for b in page["blocks"] if b["type"] == "heading"]
    assert (await api.get("/api/documents/nothing")).status_code == 404


async def test_research_sources_open(app, api):
    run_id = (await api.post("/api/runs", json={"query": "anything at all"})).json()["id"]
    await app.state.runs.wait(run_id)
    await api.post(f"/api/runs/{run_id}/answer", json={"type": "accept"})
    await app.state.runs.wait(run_id)
    run = (await api.get(f"/api/runs/{run_id}")).json()
    named = {s for f in run["gate"]["findings"].values() for s in f["sources"]}
    assert {s["name"] for s in run["sources"]} == named and len(named) == 4
    assert all(s["href"] and s["updated_at"] for s in run["sources"])


def test_only_real_citations_become_links():
    blocks = parse("Fact [2], and [9], and **bold [1]**.\n\n## Sources\n\n1. One\n2. Two")
    body, names = split_sources(blocks)
    assert names == ["One", "Two"] and len(body) == 1
    linked = str(link_citations(body, 2))
    assert "#source-2" in linked and "#source-1" in linked and "#source-9" not in linked
    assert "#source" not in str(blocks)  # the PDF renders the same tree, unlinked


# ── The home screen's rules ──────────────────────────────────────────────────


def client(name: str = "Acme", stage: str = "active", quiet: int = 1) -> tuple[Client, dict[str, datetime]]:
    row = Client(id=name, name=name, stage=stage, created_at=now())
    then = datetime(TODAY.year, TODAY.month, TODAY.day, 12).astimezone() - timedelta(days=quiet)
    return row, {name: then}


def order(status: str, pickup: date, level: str = "block") -> Order:
    issues = [] if status == "ready" else [{"field": "x", "level": level, "message": "Reference is missing"}]
    fields = {"customer": {"value": "Acme"}, "pickup_date": {"value": pickup.isoformat()}}
    return Order(id=f"o{pickup}", source_name="Booking", status=status, issues=issues, fields=fields)


def test_the_most_urgent_step_comes_first():
    acme, contact = client()
    promise = Commitment(
        id="p",
        client_id="Acme",
        client=acme,
        statement="Send the quote",
        owner="us",
        status="open",
        owner_name="",
    )
    promise.due_on = TODAY - timedelta(days=2)
    board = Board(
        clients=[acme],
        commitments=[promise],
        orders=[order("ready", TODAY + timedelta(days=12)), order("needs_review", TODAY + timedelta(days=5))],
        last_contact=contact,
    )
    steps = next_steps(board, TODAY)
    assert [s["title"] for s in steps] == ["Send the quote", "Fix “Booking”", "Accept “Booking”"]
    assert [s["waiting"] for s in steps] == [False, True, True]
    assert steps[0]["why"] == "Promised to Acme, due 2 days ago."

    # A draft for the same client is how the promise gets kept, so it takes the promise's place.
    board.drafts = [Draft(id="d", client_id="Acme", client=acme, subject="Quote", to_email="")]
    steps = next_steps(board, TODAY)
    assert steps[0]["title"] == "Check the email to Acme" and "Send the quote" not in [
        s["title"] for s in steps
    ]


def test_risks_are_grouped_by_client_and_say_why():
    acme, contact = client()
    quiet, long_ago = client("Quiet Co", quiet=30)
    lead, never = client("New Lead", stage="lead", quiet=90)
    late = Commitment(
        client_id="Acme", client=acme, statement="X", owner="us", status="open", owner_name="", id="c"
    )
    late.due_on = TODAY - timedelta(days=1)
    project = Project(id="p", client_id="Acme", client=acme, name="Move", status="proposed")
    project.due_on = TODAY + timedelta(days=5)
    board = Board(
        clients=[acme, quiet, lead],
        commitments=[late],
        projects=[project],
        orders=[order("needs_review", TODAY + timedelta(days=9))],
        last_contact=contact | long_ago | never,
    )
    found = risks(board, TODAY)
    assert [(g["client_name"], g["level"], len(g["reasons"])) for g in found] == [
        ("Acme", "high", 3),
        ("Quiet Co", "watch", 1),
    ]
    assert found[0]["client_id"] == "Acme"
    assert {r["record"] for r in found[0]["reasons"]} == {"c", "p", f"o{TODAY + timedelta(days=9)}"}


def test_a_calm_workspace_has_nothing_to_do():
    acme, contact = client()
    board = Board(clients=[acme], last_contact=contact)
    assert (next_steps(board, TODAY), risks(board, TODAY), calendar(board, TODAY)) == ([], [], [])


def test_the_calendar_covers_two_weeks_from_today():
    decision = [
        Decision(id=str(n), statement="S", decided_on=TODAY, review_on=TODAY + timedelta(days=n))
        for n in (-1, 0, 13, 14)
    ]
    days = calendar(Board(decisions=decision), TODAY)
    assert [d["date"] for d in days] == [TODAY, TODAY + timedelta(days=13)]


def test_the_calendar_names_the_client_and_when_an_order_arrives():
    acme, _ = client()
    pickup = TODAY + timedelta(days=3)

    def arriving(when):
        o = order("ready", pickup)
        o.fields = {**o.fields, "delivery_date": {"value": str(when), "quote": ""}}
        return calendar(Board(clients=[acme], orders=[o]), TODAY)[0]["items"][0]

    item = arriving(pickup + timedelta(days=30))
    assert (item["client_name"], item["client_id"]) == ("Acme", "Acme")
    assert item["until"] == pickup + timedelta(days=30)
    # A delivery before the pickup is a mistake in the email, so it is not drawn.
    assert arriving(pickup - timedelta(days=1))["until"] is None


@pytest.mark.parametrize(
    ("days", "label"),
    [
        (-20, "18 February"),
        (-3, "3 days ago"),
        (-1, "yesterday"),
        (0, "today"),
        (1, "tomorrow"),
        (9, "in 9 days"),
        (30, "9 April"),
    ],
)
def test_day_labels(days, label):
    assert day_label(TODAY + timedelta(days=days), TODAY) == label


async def test_live_documents_are_searched_and_a_failure_is_said(monkeypatch, settings):
    from strategic_analyst.tools import rag_tool
    from strategic_analyst.workspace import ask as module

    monkeypatch.setattr(module, "get_settings", lambda: SimpleNamespace(demo=False, has_documents=True))

    async def rows(query, limit):
        return [{"document_title": "Rate card", "page_number": 3, "content": "EUR 4"}]

    monkeypatch.setattr(rag_tool, "hybrid_rows", rows)
    found, note = await module.find_documents("storage")
    assert (found[0].title, found[0].link, found[0].updated_at, note) == ("Rate card, page 3", "", None, "")

    async def broken(query, limit):
        raise OSError("down")

    monkeypatch.setattr(rag_tool, "hybrid_rows", broken)
    found, note = await module.find_documents("storage")
    assert found == [] and "could not be searched" in note
