"""The studio: every node is visible, gates work, and state and memory outlive the server."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import httpx
import pytest

from strategic_analyst.main_graph import build_graph
from strategic_analyst.studio import board
from strategic_analyst.studio.app import create_app
from strategic_analyst.subgraphs.report.report_graph import report_graph
from strategic_analyst.subgraphs.research.research_graph import research_graph


@asynccontextmanager
async def running(folder):
    """A studio server on `folder`. Leaving it is the same as closing the program."""
    app = create_app(folder)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://127.0.0.1:8100") as api,
    ):
        api.studio = app.state.studio
        yield api


@pytest.fixture
async def studio(tmp_path):
    async with running(tmp_path) as api:
        yield api


async def start(api) -> str:
    profile = (await api.get("/api/studio")).json()["profiles"][0]
    response = await api.post("/api/runs", json={"profile_id": profile["id"], "query": "anything at all"})
    assert response.status_code == 201, response.text
    await api.studio.wait(response.json()["id"])
    return response.json()["id"]


async def act(api, run_id: str, action: str, body: dict | None = None) -> dict:
    response = await api.post(f"/api/runs/{run_id}/{action}", json=body)
    assert response.status_code == 202, response.text
    await api.studio.wait(run_id)
    return (await api.get(f"/api/runs/{run_id}")).json()


async def finish(api) -> dict:
    run_id = await start(api)
    for _ in range(3):
        run = await act(api, run_id, "answer", {"type": "accept"})
    return run


def nodes(run: dict, kind: str = "end") -> list[str]:
    return [e["node"] for e in run["events"] if e["kind"] == kind]


def test_the_board_shows_exactly_the_nodes_of_the_graph():
    drawn = [n.name for lane in board.LANES for n in lane.nodes]
    subgraphs = {lane.subgraph for lane in board.LANES if lane.subgraph}
    real = {*build_graph().nodes, *research_graph.nodes, *report_graph.nodes} - {"__start__"}
    assert subgraphs <= real
    assert sorted(drawn) == sorted(real - subgraphs)
    assert {end for loop in board.LOOPS for end in loop} <= real


async def test_a_run_shows_every_node_and_every_agent(studio):
    run = await finish(studio)
    assert (run["status"], run["gate"], run["error"]) == ("completed", None, "")
    every_node = {n.name for lane in board.LANES for n in lane.nodes}
    assert every_node <= set(nodes(run, "start"))
    assert every_node <= set(nodes(run))

    agents = [e for e in run["events"] if e["kind"] == "start" and e["node"] == "task_agent"]
    assert len(agents) == 5  # four questions, and one sent back
    assert len({e["task"] for e in agents}) == 5
    assert agents[0]["label"].startswith("How steady is Tidewell's weekly volume")
    assert "SUPERVISOR" not in str(agents[0]["input"]) and agents[-1]["input"]["supervisor_critique"]

    # Each call belongs to the agent that made it.
    looked_up = [e for e in run["events"] if e["kind"] == "tool" and e["node"] == "task_agent"]
    assert looked_up and {e["task"] for e in looked_up} <= {e["task"] for e in agents}
    assert looked_up[0]["name"] == "hybrid_search" and looked_up[0]["result"]


async def test_gates_stop_the_run_and_refuse_a_second_answer(studio):
    run_id = await start(studio)
    run = (await studio.get(f"/api/runs/{run_id}")).json()
    assert (run["status"], run["gate"]["kind"]) == ("awaiting_review", "plan")
    assert run["events"][-1]["kind"] == "gate" and run["events"][-1]["node"] == "hitl_plan_gate"

    first = await studio.post(f"/api/runs/{run_id}/answer", json={"type": "accept"})
    second = await studio.post(f"/api/runs/{run_id}/answer", json={"type": "accept"})
    empty = await studio.post(f"/api/runs/{run_id}/answer", json={"type": "respond", "text": " "})
    assert (first.status_code, second.status_code, empty.status_code) == (202, 409, 409)
    await studio.studio.wait(run_id)

    run = await act(studio, run_id, "answer", {"type": "respond", "text": "What about a low-volume week?"})
    assert run["gate"]["kind"] == "discoveries" and "task_5" in run["gate"]["findings"]
    run = await act(studio, run_id, "answer", {"type": "accept"})
    assert run["gate"]["kind"] == "report" and run["gate"]["blocks"] and "draft" not in run["gate"]


async def test_only_new_events_are_sent(studio):
    run_id = await start(studio)
    run = (await studio.get(f"/api/runs/{run_id}")).json()
    last = run["events"][-1]["id"]
    assert (await studio.get(f"/api/runs/{run_id}?after={last}")).json()["events"] == []
    after = (await act(studio, run_id, "answer", {"type": "accept"}))["events"]
    assert (await studio.get(f"/api/runs/{run_id}?after={last}")).json()["events"] == after[
        len(run["events"]) :
    ]


async def test_a_paused_run_continues_after_the_program_was_closed(tmp_path):
    async with running(tmp_path) as api:
        run_id = await start(api)
        await act(api, run_id, "answer", {"type": "accept"})
    async with running(tmp_path) as api:
        run = (await api.get(f"/api/runs/{run_id}")).json()
        assert (run["status"], run["gate"]["kind"]) == ("awaiting_review", "discoveries")
        await act(api, run_id, "answer", {"type": "accept"})
        run = await act(api, run_id, "answer", {"type": "accept"})
        assert run["status"] == "completed"
        pdf = await api.get(f"/api/reports/{run['reports'][0]['id']}/pdf")
        assert pdf.content.startswith(b"%PDF")
        assert "Tidewell" in (await api.get(f"/api/reports/{run['reports'][0]['id']}/markdown")).text


@pytest.mark.parametrize("how", ["stopped by hand", "program closed"])
async def test_a_run_cut_off_in_the_middle_does_not_repeat_finished_agents(tmp_path, monkeypatch, how):
    from strategic_analyst.demo.model import DemoChatModel

    hold, written = asyncio.Event(), []

    async def slow_for_one(self, messages, config=None, **_):
        if self.schema and self.schema.__name__ == "ResearchFinding":
            if "exactly: task_3" in str(messages[0]):
                await hold.wait()
            written.append(messages)
        return await answer_now(self, messages, config)

    answer_now = DemoChatModel.ainvoke
    monkeypatch.setattr(DemoChatModel, "ainvoke", slow_for_one)

    async def cut_off(api, run_id):
        assert (await api.post(f"/api/runs/{run_id}/answer", json={"type": "accept"})).status_code == 202
        for _ in range(200):
            run = (await api.get(f"/api/runs/{run_id}")).json()
            if nodes(run).count("task_agent") == 3:
                return
            await asyncio.sleep(0.02)
        raise AssertionError("three agents never finished")

    async with running(tmp_path) as api:
        run_id = await start(api)
        await cut_off(api, run_id)
        if how == "stopped by hand":
            assert (await api.post(f"/api/runs/{run_id}/stop")).status_code == 202
    assert len(written) == 3
    hold.set()
    async with running(tmp_path) as api:
        run = (await api.get(f"/api/runs/{run_id}")).json()
        assert run["status"] == "stopped" and run["events"][-1]["kind"] == "stopped"
        assert (await api.post(f"/api/runs/{run_id}/stop")).status_code == 409

        seen = len(run["events"])
        run = await act(api, run_id, "resume")
        assert (run["status"], run["gate"]["kind"]) == ("awaiting_review", "discoveries")
        started = [
            e["label"] for e in run["events"][seen:] if e["kind"] == "start" and e["node"] == "task_agent"
        ]
        # The one that was cut off, and the one the supervisor always sends back.
        assert len(started) == 2 and "cost" in started[0]
        assert len(written) == 3 + 2


async def test_a_failure_keeps_its_place(studio, monkeypatch):
    from strategic_analyst.demo.model import DemoChatModel

    run_id = await start(studio)
    works = DemoChatModel._SupervisorDiscoveries

    def breaks(*_):
        raise RuntimeError("The model is unavailable")

    monkeypatch.setattr(DemoChatModel, "_SupervisorDiscoveries", breaks)
    run = await act(studio, run_id, "answer", {"type": "accept"})
    assert run["status"] == "failed" and "unavailable" in run["error"]
    monkeypatch.setattr(DemoChatModel, "_SupervisorDiscoveries", works)
    before = nodes(run).count("task_agent")
    run = await act(studio, run_id, "resume")
    assert (run["status"], run["error"]) == ("awaiting_review", "")
    assert nodes(run).count("task_agent") == before


async def test_every_step_of_the_state_can_be_read_back(studio):
    run = await finish(studio)
    steps = (await studio.get(f"/api/runs/{run['id']}/checkpoints")).json()
    assert {s["subgraph"] for s in steps} == {"", "research_subgraph", "report_subgraph"}
    assert "planner_agent" in [n for s in steps for n in s["next"]]
    fan_out = next(s for s in steps if s["next"].count("task_agent") > 1)
    assert fan_out["next"] == ["task_agent"] * 4

    async def state(step):
        query = {"checkpoint": step["id"], "namespace": step["namespace"]}
        return (await studio.get(f"/api/runs/{run['id']}/state", params=query)).json()

    first, last = await state(steps[0]), await state(steps[-1])
    assert first["query"] and "final_report" not in first
    assert last["final_report"].startswith("# ") and len(last["research_findings"]) == 4
    assert [m["role"] for m in last["messages"][:2]] == ["human", "ai"]
    missing = {"checkpoint": "nothing"}
    assert (await studio.get(f"/api/runs/{run['id']}/state", params=missing)).status_code == 404


async def test_a_follow_up_keeps_the_conversation_and_starts_the_work_afresh(studio):
    run = await finish(studio)
    run = await act(studio, run["id"], "ask", {"query": "What if they only ship every two weeks?"})
    assert (run["status"], run["gate"]["kind"]) == ("awaiting_review", "plan")
    assert len(run["reports"]) == 1

    steps = (await studio.get(f"/api/runs/{run['id']}/checkpoints")).json()
    query = {"checkpoint": steps[-1]["id"], "namespace": steps[-1]["namespace"]}
    state = (await studio.get(f"/api/runs/{run['id']}/state", params=query)).json()
    assert len([m for m in state["messages"] if m["content"].startswith("Report saved")]) == 1
    assert state["session_notes"].startswith("Earlier in this session: Should we offer Tidewell")
    assert state["research_findings"] == {} and state["final_report"] == ""


async def test_the_planner_sees_the_newest_question_and_the_agents_the_earlier_answer(studio, monkeypatch):
    from strategic_analyst.demo.model import DemoChatModel

    asked: list[tuple[str, list]] = []
    ainvoke = DemoChatModel.ainvoke

    async def listen(self, messages, config=None, **_):
        asked.append((self.schema.__name__ if self.schema else "", messages))
        return await ainvoke(self, messages, config)

    run = await finish(studio)
    monkeypatch.setattr(DemoChatModel, "ainvoke", listen)
    monkeypatch.setattr("strategic_analyst.studio.app.demo.QUESTION", "And every two weeks?")
    await act(studio, run["id"], "ask", {"query": "And every two weeks?"})
    planner = next(m for name, m in asked if name == "ResearchPlan")
    assert planner[-1]["content"].endswith("And every two weeks?")
    assert any("Report saved" in str(m.content) for m in planner[1:-1])
    await act(studio, run["id"], "answer", {"type": "accept"})
    agent = next(m[0]["content"] for name, m in asked if "RESEARCH QUESTION:" in m[0]["content"])
    assert "Earlier in this session" in agent


async def test_long_term_memory_changes_are_shown_and_survive(tmp_path):
    async with running(tmp_path) as api:
        run = await finish(api)
        changes = {e["namespace"]: e for e in run["events"] if e["kind"] == "memory"}
        assert set(changes) == {"user_profile", "episodic_memory"}
        assert changes["user_profile"]["after"].startswith(changes["user_profile"]["before"])
        profile = run["profile_id"]
        memory = (await api.get(f"/api/profiles/{profile}/memory")).json()
        assert memory["current"]["user_profile"] == changes["user_profile"]["after"]
        newest = next(v for v in memory["history"] if v["namespace"] == "user_profile")
        assert (newest["run_id"], newest["content"]) == (run["id"], changes["user_profile"]["after"])

        url = f"/api/profiles/{profile}/memory/company_profile"
        assert (await api.put(url, json={"content": "Company: Renamed"})).status_code == 204
        assert (await api.put(url.replace("company", "secret"), json={"content": ""})).status_code == 404

    async with running(tmp_path) as api:
        memory = (await api.get(f"/api/profiles/{profile}/memory")).json()
        assert memory["current"]["company_profile"] == "Company: Renamed"
        assert "Tidewell" in memory["current"]["user_profile"]
        # The next run starts from it.
        steps = (await api.get(f"/api/runs/{await start(api)}/checkpoints")).json()
        assert steps


async def test_people_have_separate_memories(studio):
    body = {"name": "Ann Veld", "role": "Planner", "company": "Veld Cargo", "about": "Runs trucks to Lyon."}
    ann = (await studio.post("/api/profiles", json=body)).json()
    memory = (await studio.get(f"/api/profiles/{ann['id']}/memory")).json()["current"]
    assert memory["user_profile"] == "Name: Ann Veld\nRole: Planner"
    assert memory["company_profile"] == "Company: Veld Cargo\nRuns trucks to Lyon."
    assert (await studio.get(f"/api/runs?profile={ann['id']}")).json()["runs"] == []


async def test_only_this_computer_can_use_it(studio):
    elsewhere = {"host": "attacker.example"}
    assert (await studio.get("/api/studio", headers=elsewhere)).status_code == 400
    cross_site = {"origin": "http://attacker.example"}
    assert (await studio.post("/api/profiles", json={"name": "x"}, headers=cross_site)).status_code == 403
    assert (
        (await studio.get("/api/studio")).headers["content-security-policy"].startswith("default-src 'self'")
    )
