"""Memory, tool access, connectors, and report rendering, each on its own."""

from __future__ import annotations

import io
import json
import sys
from datetime import date

import httpx
import pytest
from pypdf import PdfReader

from strategic_analyst.integrations.crm import HubSpotCRM
from strategic_analyst.memory import get_memory, load_all_memory, locate, update_memory, write_memory
from strategic_analyst.reports.blocks import parse, split_report
from strategic_analyst.reports.pdf import render_pdf
from strategic_analyst.schemas import WorkedFigure
from strategic_analyst.subgraphs.report.figures import fill_in, unsupported, work_out
from strategic_analyst.tools import base

# ── Memory ───────────────────────────────────────────────────────────────────


async def test_memory_starts_with_defaults_and_is_separate_per_user(store):
    await write_memory(store, "a", "user_profile", "Name: A")
    assert (await load_all_memory(store, "a"))["user_profile"] == "Name: A"
    assert "Name: A" not in (await load_all_memory(store, "b"))["user_profile"]
    assert all((await load_all_memory(store, "b")).values())


async def test_update_keeps_what_was_there(store):
    await write_memory(store, "a", "user_preferences", "- Short reports")
    updated = await update_memory(store, "a", "user_preferences", "Use tables", "feedback")
    assert updated.splitlines() == ["- Short reports", "- Use tables"]


async def test_an_empty_reply_never_wipes_a_profile(store, monkeypatch):
    from strategic_analyst.demo.model import DemoChatModel

    empty = {"chain_of_thought": "", "updated_content": "  "}
    monkeypatch.setattr(DemoChatModel, "_MemoryUpdate", lambda *_: empty)
    await write_memory(store, "a", "user_profile", "Name: A")
    await update_memory(store, "a", "user_profile", "anything", "feedback")
    assert await get_memory(store, "a", "user_profile") == "Name: A"


async def test_each_profile_is_told_what_belongs_in_it_and_keeps_no_heading(store, monkeypatch):
    from strategic_analyst.demo.model import DemoChatModel

    asked = {}

    def reply(self, system, last):
        name = system.split("CURRENT MEMORY PROFILE (")[1].split(")")[0]
        asked[name] = system
        return {"chain_of_thought": "", "updated_content": f"{name}:\n- Something new"}

    monkeypatch.setattr(DemoChatModel, "_MemoryUpdate", reply)
    for name in ("user_profile", "company_profile", "user_preferences", "episodic_memory"):
        assert await update_memory(store, "a", name, "news", "why") == "- Something new"
    assert (
        "the user works for" in asked["company_profile"]
        and "One entry per session" in asked["episodic_memory"]
    )


async def test_memory_written_by_the_first_version_is_still_read():
    class OldStore:
        async def aget(self, namespace, key):
            return type("Item", (), {"value": "Name: A"})()

    assert await get_memory(OldStore(), "a", "user_profile") == "Name: A"
    with pytest.raises(ValueError):
        locate("a", "nonsense")


# ── Which tools a research task gets ─────────────────────────────────────────


def test_a_task_only_gets_the_tools_it_was_approved_for():
    names = {t.name for t in base.tools_for_sources(["company_db"])}
    assert names == {"hybrid_search", "semantic_search", "past_reports_search", "Done"}
    assert {t.name for t in base.tools_for_sources([])} == {"Done"}


SERVER = """
from mcp.server.fastmcp import FastMCP
app = FastMCP("files")
@app.tool()
def search_files(query: str) -> str:
    "Search files."
    return f"found {query}"
@app.tool()
def delete_file(name: str) -> str:
    "Delete a file."
    return "gone"
app.run()
"""


async def test_only_allowed_tools_load_from_an_mcp_server(tmp_path, monkeypatch):
    pytest.importorskip("langchain_mcp_adapters")
    from strategic_analyst.integrations.apps import load_app_tools

    (tmp_path / "server.py").write_text(SERVER)
    server = {"transport": "stdio", "command": sys.executable, "args": [str(tmp_path / "server.py")]}
    broken = {"transport": "stdio", "command": "/does/not/exist", "args": []}
    config = tmp_path / "mcp_servers.json"
    config.write_text(
        json.dumps({"files": {**server, "allow": ["search_files"]}, "broken": {**broken, "allow": ["x"]}})
    )
    tools = await load_app_tools(str(config))
    assert {k: [t.name for t in v] for k, v in tools.items()} == {"files": ["files_search_files"]}
    assert "found tariffs" in str(await tools["files"][0].ainvoke({"query": "tariffs"}))

    monkeypatch.setitem(base.SOURCE_TOOLS, "apps", [])
    monkeypatch.setattr(base, "ALL_TOOLS_REGISTRY", dict(base.ALL_TOOLS_REGISTRY))
    base.register_app_tools(tools["files"])
    assert "files_search_files" in {t.name for t in base.tools_for_sources(["apps"])}
    assert "files_search_files" not in {t.name for t in base.tools_for_sources(["company_db"])}


# ── HubSpot ──────────────────────────────────────────────────────────────────


async def test_hubspot_reads_every_page_and_links_contacts():
    def hubspot(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer token"
        path, after = request.url.path, request.url.params.get("after")
        if path.endswith("/companies"):
            row = {"id": "2" if after else "1", "properties": {"name": f"C{after or ''}", "domain": None}}
            return httpx.Response(
                200, json={"results": [row], **({} if after else {"paging": {"next": {"after": "9"}}})}
            )
        links = {"companies": {"results": [{"id": "1", "type": "a"}, {"id": "1", "type": "b"}]}}
        person = {"id": "7", "properties": {"firstname": "Ann", "lastname": None, "email": "a@c.example"}}
        return httpx.Response(200, json={"results": [{**person, "associations": links}]})

    companies = await HubSpotCRM("token", httpx.MockTransport(hubspot)).list_companies()
    assert [(c.id, c.name, [p.name for p in c.contacts]) for c in companies] == [
        ("1", "C", ["Ann"]),
        ("2", "C9", []),
    ]


async def test_hubspot_note_is_escaped_and_attached_to_the_company():
    sent = []

    def hubspot(request: httpx.Request) -> httpx.Response:
        sent.append((request.method, request.url.path, json.loads(request.content)))
        return httpx.Response(201, json={"id": "55"})

    crm = HubSpotCRM("token", httpx.MockTransport(hubspot))
    assert await crm.add_note("12", "Hello <b>\nthere") == "55"
    method, path, body = sent[0]
    assert (method, path) == ("POST", "/crm/objects/2026-09/notes")
    assert body["properties"]["hs_note_body"] == "Hello &lt;b&gt;<br>there"
    assert body["associations"][0]["to"]["id"] == "12"


# ── Reports ──────────────────────────────────────────────────────────────────

HOSTILE = """# Title

<script>alert(1)</script> and [link](javascript:alert(1)) and [ok](https://example.com)

#read("/etc/passwd") $ x $ #panic() \\ @ref <label> `#eval("1")`

| A | B |
|---|--:|
| #read("template.typ") | *2* |

- one
  - nested

1. first
"""


def test_report_text_is_data_in_both_views():
    title, blocks = split_report(HOSTILE)
    assert title == "Title"
    text = json.dumps(blocks)
    assert '"href": "javascript' not in text
    assert '"href": "https://example.com"' in text
    assert {b["type"] for b in blocks} == {"paragraph", "table", "list"}

    pdf = render_pdf(HOSTILE, title="", created=date(2026, 1, 2))
    printed = "".join(page.extract_text() for page in PdfReader(io.BytesIO(pdf)).pages)
    assert '#read("/etc/passwd")' in printed  # shown as written, not run
    assert "root:" not in printed
    assert "2 January 2026" in printed


@pytest.mark.parametrize("text", ["", "# Only a title", "| a |\n|---|", "> quote\n\n---\n\n```\ncode\n```"])
def test_unusual_reports_still_render(text):
    parse(text)
    assert render_pdf(text, title="", created=date(2026, 1, 2)).startswith(b"%PDF")


def test_studio_graph_imports_without_a_checkpointer():
    from strategic_analyst.main_graph import graph

    assert graph.checkpointer is None and graph.store is None


# ── Supervisor and tool loop ─────────────────────────────────────────────────


def _review_state(retry: int) -> dict:
    task = {"task_id": "task_1", "question": "How often were they late?", "data_sources": ["crm"]}
    finding = {"question": task["question"], "answer": "Not recorded.", "confidence": "low"}
    return {
        "research_tasks": [task],
        "research_findings": {"task_1": finding},
        "supervisor_retry_count": retry,
        "retrieved_context": [],
        "client_brief": "",
        "user_id": "a",
    }


async def _review(store, monkeypatch, retry: int):
    from strategic_analyst.demo.model import DemoChatModel
    from strategic_analyst.subgraphs.research.supervisor import supervisor_review

    rejection = {"task_id": "task_1", "approved": False, "critique": "Read the March note."}
    monkeypatch.setattr(DemoChatModel, "_SupervisorReview", lambda *_: rejection)
    return await supervisor_review(_review_state(retry), {"configurable": {}}, store)


async def test_agents_see_what_the_other_tasks_ask(store):
    from strategic_analyst.subgraphs.research.supervisor import research_supervisor

    state = _review_state(retry=0)
    first = state["research_tasks"][0]
    second = {**first, "task_id": "task_2", "question": "What do the delays in T1 cost?"}
    state |= {"research_tasks": [first, second], "research_findings": {}}
    command = await research_supervisor(state, {"configurable": {}}, store)
    assert [send.arg["other_tasks"] for send in command.goto] == [
        "T2. What do the delays in T1 cost?",
        "T1. How often were they late?",
    ]


def test_only_real_sources_are_kept_and_the_notes_have_one_name():
    from strategic_analyst.schemas import ResearchFinding
    from strategic_analyst.subgraphs.research.task_agent import _sources

    listed = ["Notes from the user", "Final summary", "Your notes", "Rate card (p.1)", ""]
    finding = ResearchFinding(
        task_id="t", answer="a", evidence=[], sources=listed, confidence="high", gaps=""
    )
    assert _sources(finding) == ["Your notes", "Rate card (p.1)"]


def test_model_text_has_plain_spaces_and_hyphens():
    from strategic_analyst.llm import plain_text

    figure = WorkedFigure(name="F1", label="Part\u2011load margin", expression="12\u00a0+\u202f1", unit="%")
    assert plain_text(figure).model_dump() == {
        "name": "F1",
        "label": "Part-load margin",
        "expression": "12 + 1",
        "unit": "%",
    }
    assert plain_text([{"query": "up to\u202f33\u00a0pallets"}]) == [{"query": "up to 33 pallets"}]


async def test_a_retry_keeps_the_question_that_was_approved(store, monkeypatch):
    command = await _review(store, monkeypatch, retry=0)
    (send,) = command.goto
    assert send.arg["question"] == "How often were they late?"
    assert send.arg["supervisor_critique"] == "Read the March note."


async def test_a_finding_kept_after_the_last_retry_is_not_researched_again(store, monkeypatch):
    command = await _review(store, monkeypatch, retry=2)
    assert command.goto == "discovery_synthesiser"
    assert command.update["research_findings"]["task_1"]["approved"] is True


async def test_a_question_nobody_could_answer_is_shown_as_a_gap(store):
    from strategic_analyst.subgraphs.research.supervisor import supervisor_review

    state = {**_review_state(retry=2), "research_findings": {}}
    command = await supervisor_review(state, {"configurable": {}}, store)
    finding = command.update["research_findings"]["task_1"]
    assert finding["question"] == finding["gaps"] == "How often were they late?"
    assert finding["confidence"] == "low"


def test_a_client_record_is_listed_once_whatever_the_agent_searched_for():
    from strategic_analyst.subgraphs.research.supervisor import source_list

    record = "Client record: Tidewell Homeware"
    findings = {
        "task_1": {"sources": [f"{record} freight", "Rate card (p.1)"]},
        "task_2": {"sources": [record]},
    }
    assert source_list(findings) == ["Rate card (p.1)", record]


async def test_the_loop_says_when_a_search_repeats_itself_but_not_when_it_fails(store):
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool

    from strategic_analyst.tools.loop import run_tool_loop

    @tool
    def lookup(query: str) -> str:
        """Look something up."""
        if query == "broken":
            raise RuntimeError("timed out")
        return "ten days of stock"

    queries = iter(["stock", "warehouse stock", "broken", "broken"])

    class Model:
        async def ainvoke(self, _history):
            query = next(queries, None)
            calls = [{"name": "lookup", "args": {"query": query}, "id": str(query)}] if query else []
            return AIMessage(content="", tool_calls=calls)

    session = await run_tool_loop(
        Model(), [lookup], [], store=store, user_id="a", config={}, max_iterations=6
    )
    replies = [m["content"] for m in session.messages if isinstance(m, dict)]
    assert replies[0] == "ten days of stock"
    assert "nothing more here" in replies[1]
    assert replies[2] == replies[3] and "timed out" in replies[3]


# ── Structured answers ───────────────────────────────────────────────────────


async def test_a_reply_cut_off_in_endless_spaces_is_asked_for_again(monkeypatch):
    """Seen with a live model: indented JSON that never stopped adding spaces."""
    from openai import AsyncOpenAI

    from strategic_analyst import llm
    from strategic_analyst.schemas import MemoryUpdate
    from strategic_analyst.settings import Settings

    good = json.dumps({"chain_of_thought": "", "updated_content": "Name: A"})
    replies = iter([("{   ", "length"), (good, "stop")])
    asked = []

    def respond(request: httpx.Request) -> httpx.Response:
        asked.append(json.loads(request.content))
        content, reason = next(replies)
        message = {"role": "assistant", "content": content}
        choice = {"index": 0, "message": message, "finish_reason": reason}
        usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        body = {"id": "1", "object": "chat.completion", "created": 0, "model": "m"}
        return httpx.Response(200, json={**body, "choices": [choice], "usage": usage})

    monkeypatch.setattr(llm, "get_settings", lambda: Settings(demo=False, ovh_key="invented"))
    model = llm.get_llm("utility")
    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    model.async_client = AsyncOpenAI(api_key="invented", http_client=client).chat.completions
    model.root_async_client = AsyncOpenAI(api_key="invented", http_client=client)

    result = await model.with_structured_output(MemoryUpdate).ainvoke(
        [{"role": "system", "content": "Update it."}, {"role": "user", "content": "I am A"}]
    )
    assert result.updated_content == "Name: A"
    assert len(asked) == 2


# ── Figures in reports ───────────────────────────────────────────────────────


FOUND = "LCL is EUR 118 per cbm. A container is EUR 2,450 plus EUR 260. Average 24 cbm a week."


def _worked(*expressions: str) -> list[str]:
    figures = [WorkedFigure(label="x", expression=e, unit="EUR") for e in expressions]
    return [line.split(" = ")[-1] for line in work_out(figures, FOUND).splitlines()]


def test_code_does_the_sums_and_later_figures_can_use_earlier_ones():
    assert _worked("24 * 118", "2450 + 260", "2832 - 2710", "2710 / 118") == [
        "2,832 EUR",
        "2,710 EUR",
        "122 EUR",
        "22.97 EUR",
    ]


def test_sums_are_read_with_the_units_models_add():
    assert _worked("LCL_weekly_cost = 24 cbm * 118 EUR per cbm") == ["2,832 EUR"]
    assert _worked("24\u202fcbm\u202f×\u202f118\u202fEUR/cbm", "(2\u202f450 EUR + 260 EUR) / 118") == [
        "2,832 EUR",
        "22.97 EUR",
    ]


def test_figures_can_be_used_by_name_and_unknown_names_are_left_out():
    figures = [
        WorkedFigure(name="F1", label="Weekly cost", expression="24 * 118", unit="EUR"),
        WorkedFigure(name="F2", label="Container", expression="2450 + 260", unit="EUR"),
        WorkedFigure(name="F3", label="Difference", expression="F3 = F1 - F2", unit="EUR"),
        WorkedFigure(name="F4", label="Share", expression="F3 / F1", unit="%"),
        WorkedFigure(name="F5", label="Nonsense", expression="F9 * 118", unit="EUR"),
    ]
    assert work_out(figures, FOUND).splitlines()[2:] == [
        "- Difference: 2832 - 2710 = 122 EUR",
        "- Share: (122 / 2832) * 100 = 4.31 %",
    ]


def test_writers_get_results_and_never_the_names_of_figures():
    figures = [
        WorkedFigure(name="F1", label="Weekly cost", expression="24 * 118", unit="EUR"),
        WorkedFigure(name="F2", label="Break-even", expression="7 * 95", unit="cbm"),
        WorkedFigure(name="F10", label="Container", expression="2450 + 260", unit="EUR"),
    ]
    text = "Compare F1 with F10 EUR in a table, then state F2."
    expected = "Compare 2,832 EUR with 2,710 EUR in a table, then state Break-even."
    assert fill_in(text, figures, FOUND) == expected


def test_a_margin_in_the_findings_can_be_used_as_a_fraction():
    for expression in ("1480 / 0.88", "1480 / (1 - 0.12)"):
        figure = WorkedFigure(name="F1", label="Revenue needed", expression=expression, unit="EUR")
        assert work_out([figure], "A trip costs EUR 1,480. Target margin: 12 %.").endswith("= 1,682 EUR")
        assert work_out([figure], "A trip costs EUR 1,480.") == ""


def test_a_percentage_is_a_percentage():
    margins = [
        WorkedFigure(label="Margin", expression="493 / 1682", unit="%"),
        WorkedFigure(label="Again", expression="493 / 1682 * 100", unit="%"),
    ]
    results = [
        line.split(" = ")[-1] for line in work_out(margins, "Profit EUR 493 on EUR 1,682").splitlines()
    ]
    assert results == ["29.31 %", "29.31 %"]


@pytest.mark.parametrize(
    "expression",
    ["24 * 95", "2450 *", "2450 / 0", "24 ** 118", "__import__('os')", "weekly_cost / 118", ""],
)
def test_a_sum_with_an_unknown_number_or_anything_but_arithmetic_is_left_out(expression):
    assert _worked(expression) == []


def test_numbers_that_came_from_nowhere_are_listed_for_the_reviewer():
    text = "At 24 cbm the container saves EUR 122 [1], and 95.5% arrive on time. See 3 steps."
    assert unsupported(text, FOUND + " Saving: 122") == ["95.5"]


def test_citations_by_name_are_numbered_and_unknown_ones_removed():
    from strategic_analyst.subgraphs.report.supervisor import assemble

    text = "24 cbm a week [Your notes]. EUR 118 【rate card】. Late [2]. Guess [7]. See [Your notes](x)."
    report = assemble("T", [{"title": "Costs", "content": text}], ["Your notes", "Rate card"])
    assert "24 cbm a week [1]. EUR 118 [2]. Late [2]. Guess. See [Your notes](x)." in report


# ── Planning ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("limit", "expected"), [(2, 2), (0, 1), (9, 4)])
async def test_a_plan_is_held_to_the_limit_the_user_set(store, monkeypatch, limit, expected):
    from langchain_core.messages import AIMessage, HumanMessage

    from strategic_analyst.demo import content
    from strategic_analyst.demo.model import DemoChatModel
    from strategic_analyst.nodes.planner import planner_agent

    monkeypatch.setattr(DemoChatModel, "_ResearchPlan", lambda *_: {**content.PLAN, "question_limit": limit})
    state = {
        "memory_context": await load_all_memory(store, "a"),
        "retrieved_context": [],
        "query": "Which client next?",
        "messages": [HumanMessage("Which client next?"), AIMessage("Hello.")],
    }
    update = (await planner_agent(state, {}, store)).update
    assert len(update["research_tasks"]) == expected
    assert "question_limit" not in update["plan_outline"]
