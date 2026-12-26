"""The whole research flow through the API: real graph, real gates, scripted model."""

from __future__ import annotations

import pytest


async def start(app, api) -> str:
    run_id = (await api.post("/api/runs", json={"query": "anything at all"})).json()["id"]
    await app.state.runs.wait(run_id)
    return run_id


async def answer(app, api, run_id: str, **body) -> dict:
    response = await api.post(f"/api/runs/{run_id}/answer", json=body)
    assert response.status_code == 202, response.text
    await app.state.runs.wait(run_id)
    return (await api.get(f"/api/runs/{run_id}")).json()


async def test_run_to_saved_report(app, api):
    run_id = await start(app, api)
    run = (await api.get(f"/api/runs/{run_id}")).json()
    assert (run["status"], run["gate"]["kind"], run["error"]) == ("awaiting_review", "plan", "")
    assert len(run["gate"]["research_tasks"]) == 4

    run = await answer(app, api, run_id, type="accept")
    assert run["gate"]["kind"] == "discoveries"
    # The first answer to "why were deliveries late" is too thin and must have been sent back.
    (sent_back,) = [e["detail"] for e in run["events"] if "sent back" in e["detail"]]
    assert sent_back.startswith("3 accepted, 1 sent back for more\n")
    assert "missed the cut-off" in run["gate"]["findings"]["task_2"]["answer"]

    run = await answer(app, api, run_id, type="accept")
    assert run["gate"]["kind"] == "report"

    run = await answer(app, api, run_id, type="accept")
    assert (run["status"], run["phase"]) == ("completed", "end")

    report = (await api.get(f"/api/reports/{run['report_id']}")).json()
    assert report["client_name"] == "Tidewell Homeware"
    pdf = await api.get(f"/api/reports/{run['report_id']}/pdf")
    assert pdf.content.startswith(b"%PDF")


async def test_follow_up_adds_a_task_and_keeps_earlier_findings(app, api):
    run_id = await start(app, api)
    before = await answer(app, api, run_id, type="accept")
    after = await answer(app, api, run_id, type="respond", text="What about a low-volume week?")

    assert set(after["gate"]["findings"]) - set(before["gate"]["findings"]) == {"task_5"}
    assert "EUR 350" in after["gate"]["findings"]["task_5"]["answer"]
    answered = [e["title"] for e in after["events"] if e["title"].startswith("Answered")]
    assert len(answered) == 4 + 1 + 1  # four tasks, one retry, one follow-up: nothing re-run


async def test_edited_plan_runs_exactly_as_edited(app, api):
    run_id = await start(app, api)
    run = (await api.get(f"/api/runs/{run_id}")).json()
    run = await answer(app, api, run_id, type="edit", tasks=run["gate"]["research_tasks"][:1])
    assert run["gate"]["kind"] == "discoveries"
    assert list(run["gate"]["findings"]) == ["task_1"]


async def test_edited_section_survives_into_the_report(app, api):
    run_id = await start(app, api)
    await answer(app, api, run_id, type="accept")
    run = await answer(app, api, run_id, type="accept")
    run = await answer(app, api, run_id, type="edit", sections={"section_1": {"content": "My own wording."}})
    assert run["gate"]["kind"] == "report"
    assert run["gate"]["report_sections"]["section_1"]["content"] == "My own wording."

    run = await answer(app, api, run_id, type="accept")
    markdown = (await api.get(f"/api/reports/{run['report_id']}/markdown")).text
    assert "My own wording." in markdown
    assert "Options compared" in markdown


async def test_replan_clears_old_findings(app, api):
    run_id = await start(app, api)
    await answer(app, api, run_id, type="accept")
    await answer(app, api, run_id, type="accept")
    run = await answer(app, api, run_id, type="respond", text="re-plan: only look at cost")
    assert run["gate"]["kind"] == "plan"
    task = next(t for t in run["gate"]["research_tasks"] if "cost" in t["question"])
    run = await answer(app, api, run_id, type="edit", tasks=[task])
    assert len(run["gate"]["findings"]) == 1


async def test_ending_a_run_saves_nothing(app, api):
    run_id = await start(app, api)
    before = len((await api.get("/api/reports")).json())
    run = await answer(app, api, run_id, type="ignore")
    assert run["status"] == "cancelled"
    assert len((await api.get("/api/reports")).json()) == before


async def test_a_gate_can_only_be_answered_once(app, api):
    run_id = await start(app, api)
    first = await api.post(f"/api/runs/{run_id}/answer", json={"type": "accept"})
    second = await api.post(f"/api/runs/{run_id}/answer", json={"type": "accept"})
    assert (first.status_code, second.status_code) == (202, 409)
    await app.state.runs.wait(run_id)


async def test_feedback_is_remembered_with_history(app, api):
    run_id = await start(app, api)
    await answer(app, api, run_id, type="respond", text="Keep it to three questions")
    context = (await api.get("/api/context")).json()
    assert "Keep it to three questions" in context["current"]["user_preferences"]
    assert "Reports as PDF" in context["current"]["user_preferences"]
    assert any(
        h["namespace"] == "user_preferences" and h["reason"].startswith("Research")
        for h in context["history"]
    )


async def test_failure_is_reported_and_can_be_retried(app, api, monkeypatch):
    from strategic_analyst.demo.model import DemoChatModel

    def broken(self, system, last):
        raise RuntimeError("model unavailable")

    working = DemoChatModel._ResearchPlan
    monkeypatch.setattr(DemoChatModel, "_ResearchPlan", broken)
    run_id = await start(app, api)
    run = (await api.get(f"/api/runs/{run_id}")).json()
    assert run["status"] == "failed"
    assert "model unavailable" in run["error"]

    monkeypatch.setattr(DemoChatModel, "_ResearchPlan", working)
    assert (await api.post(f"/api/runs/{run_id}/retry")).status_code == 202
    await app.state.runs.wait(run_id)
    run = (await api.get(f"/api/runs/{run_id}")).json()
    assert run["gate"]["kind"] == "plan"
    # Resumed from the checkpoint, not from the beginning.
    assert sum(e["title"].startswith("Read your profile") for e in run["events"]) == 1


async def test_a_claim_the_reviewer_still_disputes_is_shown_before_approval(app, api, monkeypatch):
    from strategic_analyst.demo.model import DemoChatModel

    reviewed = DemoChatModel._SupervisorReview

    def disputes_one_section(self, system, last):
        if last.startswith("Section title: What we do not know"):
            return {"task_id": "", "approved": False, "critique": "'EUR 9' is not in the findings."}
        return reviewed(self, system, last)

    monkeypatch.setattr(DemoChatModel, "_SupervisorReview", disputes_one_section)
    run_id = await start(app, api)
    await answer(app, api, run_id, type="accept")
    run = await answer(app, api, run_id, type="accept")
    sections = run["gate"]["report_sections"]
    ((sid, section),) = [(k, s) for k, s in sections.items() if s["concern"]]
    assert section["concern"] == "'EUR 9' is not in the findings."

    # Once a person has rewritten the section it is their call.
    run = await answer(app, api, run_id, type="edit", sections={sid: {"content": "Ask for the forecast."}})
    assert not any(s["concern"] for s in run["gate"]["report_sections"].values())


async def test_one_unreadable_answer_is_asked_for_again(app, api, monkeypatch):
    """Seen with a live model: broken JSON for one question used to end the whole run."""
    from strategic_analyst.demo.model import DemoChatModel

    readable, broken = DemoChatModel._ResearchFinding, []

    def once_broken(self, system, last):
        if not broken:
            broken.append(1)
            return {"answer": "cut off"}  # not a valid finding
        return readable(self, system, last)

    monkeypatch.setattr(DemoChatModel, "_ResearchFinding", once_broken)
    run = await answer(app, api, await start(app, api), type="accept")
    assert (run["status"], run["gate"]["kind"]) == ("awaiting_review", "discoveries")
    assert len(run["gate"]["findings"]) == 4


@pytest.mark.parametrize("body", [{"type": "respond", "text": " "}, {"type": "edit"}])
async def test_empty_answers_are_refused(app, api, body):
    run_id = await start(app, api)
    assert (await api.post(f"/api/runs/{run_id}/answer", json=body)).status_code == 422
