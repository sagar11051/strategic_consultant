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
