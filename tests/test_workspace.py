"""Sign-in, separation between workspaces, and the rule that nothing leaves without a person's approval."""

from __future__ import annotations

from datetime import date, timedelta

import httpx
import pytest
from sqlalchemy import select

from strategic_analyst.integrations import mail
from strategic_analyst.server import auth
from strategic_analyst.server.app import create_app, lifespan
from strategic_analyst.settings import Settings
from strategic_analyst.workspace import db
from strategic_analyst.workspace.models import Activity, Draft, Order, User, Workspace

PASSWORD = "a long enough password"


async def add_user(email: str = "sam@other.example") -> None:
    async with db.session() as s:
        workspace = Workspace(name="Other Company")
        s.add(workspace)
        await s.flush()
        s.add(
            User(
                workspace_id=workspace.id, email=email, name="Sam", password_hash=auth.hash_password(PASSWORD)
            )
        )


async def client_named(api, name: str) -> dict:
    return next(c for c in (await api.get("/api/clients")).json() if c["name"] == name)


# ── Sign-in ──────────────────────────────────────────────────────────────────


async def test_every_data_route_needs_a_session(app, anonymous):
    open_routes = {"/api/session", "/api/login", "/api/demo-login", "/api/logout"}
    from strategic_analyst.server.routes import router

    checked = 0
    for route in router.routes:
        if route.path in open_routes:
            continue
        for method in route.methods - {"HEAD"}:
            path = route.path.replace("{", "").replace("}", "")
            response = await anonymous.request(method, path)
            assert response.status_code == 401, (method, path)
            checked += 1
    assert checked > 30


async def test_password_sign_in_and_sign_out(anonymous):
    await add_user()
    wrong = await anonymous.post("/api/login", json={"email": "sam@other.example", "password": "no"})
    unknown = await anonymous.post("/api/login", json={"email": "who@other.example", "password": "no"})
    assert (wrong.status_code, wrong.json()) == (unknown.status_code, unknown.json())

    good = await anonymous.post("/api/login", json={"email": "Sam@Other.example", "password": PASSWORD})
    assert good.status_code == 204
    cookie = good.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie
    token = anonymous.cookies[auth.COOKIE]
    assert (await anonymous.get("/api/today")).status_code == 200

    await anonymous.post("/api/logout")
    anonymous.cookies.set(auth.COOKIE, token)  # an old cookie must be dead on the server too
    assert (await anonymous.get("/api/today")).status_code == 401


async def test_repeated_wrong_passwords_are_slowed_down(anonymous):
    auth._failures.clear()
    body = {"email": "guess@other.example", "password": "no"}
    codes = [(await anonymous.post("/api/login", json=body)).status_code for _ in range(9)]
    assert codes == [401] * 8 + [429]


async def test_writes_from_other_sites_are_refused(api):
    body = {"name": "X"}
    foreign = await api.post("/api/clients", json=body, headers={"Origin": "https://evil.example"})
    own = await api.post("/api/clients", json=body, headers={"Origin": "http://test"})
    assert (foreign.status_code, own.status_code) == (403, 201)


async def test_demo_sign_in_does_not_exist_outside_the_demo(anonymous, monkeypatch):
    monkeypatch.setattr("strategic_analyst.server.routes.get_settings", lambda: Settings())
    assert (await anonymous.post("/api/demo-login")).status_code == 404


# ── Separation between workspaces ────────────────────────────────────────────


async def test_one_workspace_cannot_see_or_change_another(app, api, monkeypatch):
    client = await client_named(api, "Tidewell Homeware")
    order = (await api.get("/api/orders")).json()["orders"][0]
    draft = (await api.get("/api/drafts")).json()[0]
    report = (await api.get("/api/reports")).json()[0]
    commitment = (await api.get("/api/commitments")).json()[0]
    project = (await api.get("/api/projects")).json()[0]
    decision = (await api.get("/api/decisions")).json()[0]
    asked = (await api.post("/api/ask", json={"question": "What is late?"})).json()["id"]
    run_id = (await api.post("/api/runs", json={"query": "anything at all"})).json()["id"]
    await app.state.runs.wait(run_id)

    await add_user()
    # The demo swaps in its own question and client, so check the path real users take.
    for module in ("server.routes", "workspace.ask"):
        monkeypatch.setattr(f"strategic_analyst.{module}.get_settings", lambda: Settings())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as other:
        await other.post("/api/login", json={"email": "sam@other.example", "password": PASSWORD})
        for path in ("clients", "projects", "commitments", "decisions", "reports", "drafts"):
            assert (await other.get(f"/api/{path}")).json() == [], path
        assert (await other.get("/api/orders")).json()["orders"] == []
        assert (await other.get("/api/runs")).json()["runs"] == []
        assert "Mara" not in (await other.get("/api/context")).text
        nothing = (await other.get("/api/ask")).json()
        assert (nothing["scope"], nothing["recent"], nothing["examples"]) == ([], [], [])
        home = (await other.get("/api/today")).json()
        assert not any(home.values()), home

        c, o, d, r = client["id"], order["id"], draft["id"], report["id"]
        attempts = [
            ("GET", f"clients/{c}", None),
            ("PATCH", f"clients/{c}", {"stage": "closed"}),
            ("POST", f"clients/{c}/notes", {"body": "hello"}),
            ("POST", f"clients/{c}/contacts", {"name": "X"}),
            ("POST", f"clients/{c}/crm-note", {"body": "hello"}),
            ("POST", "projects", {"client_id": c, "name": "X"}),
            ("PATCH", f"projects/{project['id']}", {"status": "done"}),
            ("POST", "commitments", {"client_id": c, "statement": "X"}),
            ("PATCH", f"commitments/{commitment['id']}", {"status": "done"}),
            ("POST", "decisions", {"client_id": c, "statement": "X"}),
            ("PATCH", f"decisions/{decision['id']}", {"status": "replaced"}),
            ("GET", f"ask/{asked}", None),
            ("GET", "documents/tidewell-shipment-log", None),
            ("POST", "drafts", {"client_id": c, "goal": "say hello"}),
            ("PATCH", f"drafts/{d}", {"body": "X"}),
            ("POST", f"drafts/{d}/approve", None),
            ("GET", f"drafts/{d}/eml", None),
            ("GET", f"reports/{r}", None),
            ("GET", f"reports/{r}/pdf", None),
            ("GET", f"reports/{r}/markdown", None),
            ("PATCH", f"orders/{o}", {"values": {"goods": "X"}}),
            ("POST", f"orders/{o}/accept", None),
            ("POST", f"orders/{o}/reject", None),
            ("POST", "runs", {"query": "anything at all", "client_id": c}),
            ("GET", f"runs/{run_id}", None),
            ("POST", f"runs/{run_id}/answer", {"type": "accept"}),
            ("POST", f"runs/{run_id}/retry", None),
        ]
        for method, path, body in attempts:
            response = await other.request(method, f"/api/{path}", json=body)
            assert response.status_code == 404, (method, path, response.status_code, response.text)


# ── Notes and commitments ────────────────────────────────────────────────────


async def test_promises_in_a_note_become_suggestions(api):
    client = await client_named(api, "Brannock Cycles")
    note = "We will send the first two weeks of results by Friday. Nice weather. Jonas will send addresses."
    saved = (await api.post(f"/api/clients/{client['id']}/notes", json={"body": note})).json()
    assert saved["suggested"] == 2

    suggested = [c for c in (await api.get("/api/commitments")).json() if c["status"] == "suggested"]
    ours = next(c for c in suggested if c["owner"] == "us")
    assert ours["quote"] in note
    assert date.today() < date.fromisoformat(ours["due_on"]) <= date.today() + timedelta(days=7)
    assert next(c for c in suggested if c["owner"] == "them")["owner_name"] == "Jonas"


async def test_a_commitment_the_note_does_not_contain_is_dropped(api, monkeypatch):
    from strategic_analyst.demo.model import DemoChatModel

    invented = {"statement": "Give a discount", "owner": "us", "quote": "we will give a discount"}
    monkeypatch.setattr(DemoChatModel, "_ExtractedCommitments", lambda *_: {"commitments": [invented]})
    client = await client_named(api, "Brannock Cycles")
    saved = (await api.post(f"/api/clients/{client['id']}/notes", json={"body": "Good call today."})).json()
    assert saved["suggested"] == 0


async def test_a_note_is_kept_when_the_model_fails(api, monkeypatch):
    from strategic_analyst.demo.model import DemoChatModel

    monkeypatch.setattr(DemoChatModel, "_ExtractedCommitments", lambda *_: 1 / 0)
    client = await client_named(api, "Brannock Cycles")
    saved = await api.post(f"/api/clients/{client['id']}/notes", json={"body": "We will call back."})
    assert (saved.status_code, bool(saved.json()["warning"])) == (201, True)
    detail = (await api.get(f"/api/clients/{client['id']}")).json()
    assert detail["activity"][0]["body"] == "We will call back."


# ── Emails ───────────────────────────────────────────────────────────────────


@pytest.fixture
async def draft(api) -> dict:
    """An unapproved draft with its gap filled in."""
    client = await client_named(api, "Tidewell Homeware")
    created = await api.post("/api/drafts", json={"client_id": client["id"], "goal": "Propose the pilot"})
    found = next(d for d in (await api.get("/api/drafts")).json() if d["id"] == created.json()["id"])
    refused = await api.post(f"/api/drafts/{found['id']}/approve")
    assert refused.status_code == 422 and "[meeting date]" in refused.json()["detail"]
    body = found["body"].replace("[meeting date]", "Tuesday")
    return (await api.patch(f"/api/drafts/{found['id']}", json={"body": body})).json()


@pytest.fixture
def outbox(monkeypatch) -> list:
    sent: list = []

    async def send(message):
        sent.append(message)

    monkeypatch.setattr(mail, "send", send)
    live = Settings(smtp_host="smtp.example", smtp_from="Mara <mara@kestrelquay.example>")
    monkeypatch.setattr("strategic_analyst.server.routes.get_settings", lambda: live)
    return sent


async def test_only_an_approved_email_is_sent_and_only_once(api, draft, outbox):
    url = f"/api/drafts/{draft['id']}"
    assert (await api.post(f"{url}/send")).status_code == 409
    assert (await api.get(f"{url}/eml")).status_code == 409
    assert outbox == []

    await api.post(f"{url}/approve")
    assert (await api.post(f"{url}/send")).json()["status"] == "sent"
    assert (await api.post(f"{url}/send")).status_code == 409
    assert (await api.patch(url, json={"body": "too late"})).status_code == 409
    assert [m["To"] for m in outbox] == ["priya@tidewell.example"]


async def test_editing_takes_the_approval_back(api, draft, outbox):
    url = f"/api/drafts/{draft['id']}"
    await api.post(f"{url}/approve")
    edited = (await api.patch(url, json={"subject": "New subject"})).json()
    assert (edited["status"], edited["approved_by"]) == ("draft", "")
    assert (await api.post(f"{url}/send")).status_code == 409
    assert outbox == []


async def test_a_refused_email_is_not_marked_sent(api, draft, outbox, monkeypatch):
    async def refuse(message):
        raise OSError("connection refused")

    monkeypatch.setattr(mail, "send", refuse)
    url = f"/api/drafts/{draft['id']}"
    await api.post(f"{url}/approve")
    assert (await api.post(f"{url}/send")).status_code == 502
    status = next(d for d in (await api.get("/api/drafts")).json() if d["id"] == draft["id"])["status"]
    assert status == "approved"


async def test_eml_opens_as_a_draft(api, draft):
    url = f"/api/drafts/{draft['id']}"
    await api.post(f"{url}/approve")
    eml = (await api.get(f"{url}/eml")).text
    assert "X-Unsent: 1" in eml and "To: priya@tidewell.example" in eml


@pytest.mark.parametrize(
    "address", ["", "nobody", "a@b.example, c@d.example", "a@b.example\nBcc: x@y.example"]
)
async def test_an_email_needs_exactly_one_address(api, draft, address):
    await api.patch(f"/api/drafts/{draft['id']}", json={"to_email": address})
    assert (await api.post(f"/api/drafts/{draft['id']}/approve")).status_code == 422


async def test_a_failed_draft_gives_a_clear_error(api, monkeypatch):
    from strategic_analyst.demo.model import DemoChatModel

    monkeypatch.setattr(DemoChatModel, "_EmailDraft", lambda *_: 1 / 0)
    client = await client_named(api, "Tidewell Homeware")
    response = await api.post("/api/drafts", json={"client_id": client["id"], "goal": "Say hello"})
    assert (response.status_code, "Try again" in response.json()["detail"]) == (502, True)


# ── CRM, context, restarts ───────────────────────────────────────────────────


async def test_crm_sync_adds_once_and_keeps_our_own_fields(api):
    first = (await api.post("/api/crm/sync")).json()
    client = await client_named(api, "Tidewell Homeware")
    await api.patch(f"/api/clients/{client['id']}", json={"stage": "paused", "next_step": "Wait"})
    second = (await api.post("/api/crm/sync")).json()
    assert (first["added"], second["added"]) == (1, 0)
    after = await client_named(api, "Tidewell Homeware")
    assert (after["stage"], after["next_step"]) == ("paused", "Wait")


async def test_context_edits_keep_the_earlier_version(api):
    before = (await api.get("/api/context")).json()["current"]["company_profile"]
    after = (await api.put("/api/context/company_profile", json={"content": "Replaced"})).json()
    assert after["current"]["company_profile"] == "Replaced"
    assert before in [h["content"] for h in after["history"]]
    assert (await api.put("/api/context/anything", json={"content": "x"})).status_code == 404


async def test_restart_leaves_nothing_stuck(app, api, settings):
    run_id = (await api.post("/api/runs", json={"query": "anything at all"})).json()["id"]
    await app.state.runs.wait(run_id)
    async with db.session() as s:
        order = (await s.scalars(select(Order))).first()
        draft = (await s.scalars(select(Draft))).first()
        order.status, draft.status = "delivering", "sending"
        order_id, draft_id = order.id, draft.id

    second = create_app()
    async with lifespan(second), db.session() as s:
        assert (await s.get(Order, order_id)).status == "delivery_failed"
        assert (await s.get(Draft, draft_id)).status == "draft"
        notices = list(await s.scalars(select(Activity.body).where(Activity.kind == "notice")))
        assert len(notices) == 1 and "Check your sent mail" in notices[0]
        # The demo keeps checkpoints in memory, so a paused run cannot be resumed after a restart.
        run = await second.state.runs._graph.aget_state({"configurable": {"thread_id": run_id}})
        assert not run.next
