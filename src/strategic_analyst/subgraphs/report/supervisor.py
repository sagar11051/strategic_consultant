"""
Report supervisor.

  report_supervisor  plans the sections, then fans them out with Send()
  section_reviewer   checks new sections; sends weak ones back with a critique
  report_assembler   joins sections in order and appends the source list. No LLM: a model asked to
                     "polish" a whole report can drop paragraphs or change figures.
"""

from __future__ import annotations

import asyncio
import re
from typing import Literal

from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore
from langgraph.types import Command, Send

from strategic_analyst.configuration import AgentConfiguration
from strategic_analyst.llm import get_llm
from strategic_analyst.prompts import REPORT_SUPERVISOR_SYSTEM_PROMPT, SECTION_REVIEW_PROMPT
from strategic_analyst.schemas import RESET, AgentState, ReportStructure, SupervisorReview


def _send(
    state: AgentState, section_id: str, title: str, instructions: str, order: int, critique: str = ""
) -> Send:
    memory = state["memory_context"]
    return Send(
        "writer_agent",
        {
            "section_id": section_id,
            "section_title": title,
            "section_instructions": instructions,
            "order": order,
            "sources": state["sources"],
            "research_findings": state["research_findings"],
            "supervisor_summary": state["supervisor_summary"],
            "user_preferences": memory["user_preferences"],
            "user_profile": memory["user_profile"],
            "supervisor_critique": critique,
            "user_id": state["user_id"],
            "messages": [],
        },
    )


async def report_supervisor(state: AgentState, config: RunnableConfig, store: BaseStore) -> Command:
    memory = state["memory_context"]
    structure: ReportStructure = await (
        get_llm("primary")
        .with_structured_output(ReportStructure)
        .ainvoke(
            [
                {
                    "role": "system",
                    "content": REPORT_SUPERVISOR_SYSTEM_PROMPT.format(
                        user_profile=memory["user_profile"],
                        user_preferences=memory["user_preferences"],
                        company_profile=memory["company_profile"],
                    ),
                },
                {
                    "role": "user",
                    "content": f"Research plan:\n{state['research_plan']}\n\n"
                    f"Research summary:\n{state['supervisor_summary']}\n\nPlan the report.",
                },
            ]
        )
    )
    return Command(
        goto=[
            _send(
                state,
                f"section_{i}",
                s.title,
                f"{s.instructions}\nTarget about {s.word_count_target} words.\n{structure.formatting_notes}",
                i,
            )
            for i, s in enumerate(structure.sections, 1)
        ],
        update={
            "report_title": structure.title,
            "report_sections": {RESET: True},
            "current_phase": "reporting",
            "messages": [
                {"role": "assistant", "content": f"Writing {len(structure.sections)} sections in parallel."}
            ],
        },
    )


async def section_reviewer(
    state: AgentState, config: RunnableConfig, store: BaseStore
) -> Command[Literal["writer_agent", "report_assembler"]]:
    sections = state["report_sections"]
    retry = state.get("supervisor_retry_count", 0)
    if retry >= AgentConfiguration.from_runnable_config(config).max_supervisor_retries:
        return Command(goto="report_assembler")

    llm = get_llm("utility", temperature=0.0).with_structured_output(SupervisorReview)
    pending = [(sid, s) for sid, s in sections.items() if not s.get("approved")]

    async def review(section: dict) -> SupervisorReview:
        return await llm.ainvoke(
            [
                {"role": "system", "content": SECTION_REVIEW_PROMPT},
                {
                    "role": "user",
                    "content": f"Section title: {section['title']}\n"
                    f"Instructions were: {section['instructions']}\n\n"
                    f"Section content:\n{section['content'] or '(empty)'}",
                },
            ]
        )

    reviews = list(zip(pending, await asyncio.gather(*(review(s) for _, s in pending)), strict=True))
    rejected = [
        _send(state, sid, s["title"], s["instructions"], s["order"], r.critique)
        for (sid, s), r in reviews
        if not r.approved
    ]
    return Command(
        goto=rejected or "report_assembler",
        update={
            "report_sections": {sid: {**s, "approved": True} for (sid, s), r in reviews if r.approved},
            "supervisor_retry_count": retry + 1 if rejected else retry,
        },
    )


async def report_assembler(state: AgentState, config: RunnableConfig, store: BaseStore) -> dict:
    sections = sorted(state["report_sections"].values(), key=lambda s: s["order"])
    return {
        "report_draft": assemble(state["report_title"], sections, state["sources"]),
        "current_phase": "final",
        "messages": [{"role": "assistant", "content": "Report draft ready for review."}],
    }


def assemble(title: str, sections: list[dict], sources: list[str]) -> str:
    parts = [f"# {title}"]
    parts += [f"## {s['title']}\n\n{_clean(s['title'], s['content'], len(sources))}" for s in sections]
    if sources:
        parts.append("## Sources\n\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(sources, 1)))
    return "\n\n".join(parts)


def _clean(title: str, content: str, source_count: int) -> str:
    """Drop a repeated section title and any citation that points at no source."""
    first, _, rest = content.strip().partition("\n")
    if first.startswith("#") and first.lstrip("# ").strip().lower() == title.strip().lower():
        content = rest.strip()
    return re.sub(
        r" ?\[(\d{1,3})\](?!\()", lambda m: m[0] if 1 <= int(m[1]) <= source_count else "", content
    ).strip()
