"""
Tool registry.

Each agent gets a fixed list of tool names (CLAUDE.md, "Tools Per Agent"). Research task agents are
narrower still: they only get the tools behind the data sources their task was approved for, so a task
marked `company_db` has no way to send its question to a web search.
"""

from __future__ import annotations

from collections.abc import Iterable

from langchain_core.tools import BaseTool

from strategic_analyst.prompts import SOURCE_DESCRIPTIONS
from strategic_analyst.settings import get_settings
from strategic_analyst.tools.client_tools import client_lookup
from strategic_analyst.tools.memory_tools import memory_search_tool, write_memory_tool
from strategic_analyst.tools.question_tool import Done, Question
from strategic_analyst.tools.rag_tool import hybrid_search, past_reports_search, semantic_search
from strategic_analyst.tools.web_search_tool import web_read_tool, web_search_tool

SOURCE_TOOLS: dict[str, list[str]] = {
    "company_db": ["hybrid_search", "semantic_search", "past_reports_search"],
    "crm": ["client_lookup"],
    "web": ["web_search_tool", "web_read_tool"],
    "apps": [],  # filled by register_app_tools
}

REPORT_WRITER_TOOLS: list[str] = ["semantic_search", "hybrid_search", "memory_search_tool", "Done"]

ALL_TOOLS_REGISTRY: dict[str, BaseTool] = {
    t.name: t
    for t in (
        semantic_search,
        hybrid_search,
        past_reports_search,
        client_lookup,
        web_search_tool,
        web_read_tool,
        memory_search_tool,
        write_memory_tool,
        Question,
        Done,
    )
}


def register_app_tools(tools: Iterable[BaseTool]) -> None:
    """Add tools from connected MCP servers. They are only offered to tasks approved for `apps`."""
    for t in tools:
        if t.name in ALL_TOOLS_REGISTRY and t.name not in SOURCE_TOOLS["apps"]:
            raise ValueError(f"Connected app tool '{t.name}' clashes with a built-in tool name.")
        ALL_TOOLS_REGISTRY[t.name] = t
        if t.name not in SOURCE_TOOLS["apps"]:
            SOURCE_TOOLS["apps"].append(t.name)


def get_tools(names: Iterable[str]) -> list[BaseTool]:
    return [ALL_TOOLS_REGISTRY[name] for name in names]


def available_sources(workspace_id: str = "") -> list[str]:
    """Data sources that would return something in this session."""
    settings = get_settings()
    sources = []
    if settings.demo or settings.has_documents:
        sources.append("company_db")
    if workspace_id:
        sources.append("crm")
    if settings.tavily_api_key and not settings.demo:
        sources.append("web")
    if SOURCE_TOOLS["apps"]:
        sources.append("apps")
    return sources


def describe_sources(workspace_id: str = "") -> str:
    names = ", ".join(SOURCE_TOOLS["apps"])
    lines = [f"- {SOURCE_DESCRIPTIONS[s].format(names=names)}" for s in available_sources(workspace_id)]
    return "\n".join(lines) or "- none connected: plan tasks that reason from the context given"


def tools_for_sources(data_sources: Iterable[str]) -> list[BaseTool]:
    """Tools for one research task: whatever its approved sources allow, plus Done."""
    names = [name for source in data_sources for name in SOURCE_TOOLS.get(source, [])]
    return get_tools(dict.fromkeys([*names, "Done"]))
