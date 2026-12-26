"""
Report supervisor.

  report_supervisor  plans the sections, then fans them out with Send()
  section_reviewer   checks every claim against the findings; sends a section back once with a critique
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
from strategic_analyst.subgraphs.report.figures import fill_in, unsupported, work_out


def findings_text(findings: dict) -> str:
    """Every finding with its evidence, as planners, writers, and reviewers read it."""
    return "\n\n".join(
        f"**{f['question']}**\n{f['answer']}\n"
        + "".join(f"- {e}\n" for e in f["evidence"])
        + f"Sources: {'; '.join(f['sources']) or 'none'}"
        + (f"\nNot known: {f['gaps']}" if f.get("gaps") else "")
        for f in findings.values()
    )


def _reader(state: AgentState) -> str:
    """Only this much of the profile. Given all of it, a writer named the user's other client in a report."""
    role, company = state.get("user_role") or "a manager", state.get("company_name")
    return f"{role} at {company}" if company and company not in role else role


def _send(state: AgentState, section_id: str, section: dict, brief: dict, critique: str = "") -> Send:
    memory = state["memory_context"]
    return Send(
        "writer_agent",
        {
            "section_id": section_id,
            "section_title": section["title"],
            "section_instructions": section["instructions"],
            "order": section["order"],
            "previous_draft": section.get("content", ""),
            "brief": brief,
            "sources": state["sources"],
            "findings": findings_text(state["research_findings"]),
            "user_preferences": memory["user_preferences"],
            "reader": _reader(state),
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
                        reader=_reader(state),
                        user_preferences=memory["user_preferences"],
                        company_profile=memory["company_profile"],
                    ),
                },
                {
                    "role": "user",
                    "content": f"Research plan:\n{state['research_plan']}\n\n"
                    f"Research summary:\n{state['supervisor_summary']}\n\n"
                    f"Research findings:\n{findings_text(state['research_findings'])}\n\nPlan the report.",
                },
            ]
        )
    )
    facts = f"{findings_text(state['research_findings'])}\n{state.get('client_brief') or ''}"
    brief = {
        "question": state["query"],
        "answer": fill_in(structure.answer, structure.figures, facts),
        "figures": work_out(structure.figures, facts) or "None.",
        "titles": [s.title for s in structure.sections],
    }
    return Command(
        goto=[
            _send(
                state,
                f"section_{i}",
                {
                    "title": s.title,
                    "instructions": f"{fill_in(s.instructions, structure.figures, facts)}\nAt most {s.word_count_target} words.\n"
                    f"{structure.formatting_notes}",
                    "order": i,
                },
                brief,
            )
            for i, s in enumerate(structure.sections, 1)
        ],
        update={
            "report_title": re.sub(r"^report( plan)?\s*[-–—:]\s*", "", structure.title, flags=re.IGNORECASE),
            "report_brief": brief,
            "report_sections": {RESET: True},
            "supervisor_retry_count": 0,
            "current_phase": "reporting",
            "messages": [
                {"role": "assistant", "content": f"Writing {len(structure.sections)} sections in parallel."}
            ],
        },
    )


async def section_reviewer(
    state: AgentState, config: RunnableConfig, store: BaseStore
) -> Command[Literal["writer_agent", "report_assembler"]]:
    """Send unsupported sections back. What is still disputed after that goes to the person at gate 3."""
    rewrites = state.get("supervisor_retry_count", 0)
    final = rewrites >= AgentConfiguration.from_runnable_config(config).max_section_rewrites
    brief, evidence = state["report_brief"], findings_text(state["research_findings"])
    known = f"{evidence}\n{brief['figures']}\n{state['query']}"

    llm = get_llm("primary", temperature=0.0).with_structured_output(SupervisorReview)
    system = SECTION_REVIEW_PROMPT.format(findings=evidence, **brief)
    pending = [(sid, s) for sid, s in state["report_sections"].items() if not s.get("approved")]

    async def review(section: dict) -> SupervisorReview:
        odd = ", ".join(unsupported(section["content"], known)) or "none"
        return await llm.ainvoke(
            [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": f"Section title: {section['title']}\n"
                    f"Instructions were: {section['instructions']}\n"
                    f"Numbers that are in neither the findings nor the agreed figures: {odd}\n\n"
                    f"Section content:\n{section['content'] or '(empty)'}",
                },
            ]
        )

    reviews = list(zip(pending, await asyncio.gather(*(review(s) for _, s in pending)), strict=True))
    settled = {sid: {**s, "approved": True, "concern": ""} for (sid, s), r in reviews if r.approved}
    disputed = [(sid, s, r.critique) for (sid, s), r in reviews if not r.approved]
    if final:
        settled |= {sid: {**s, "approved": True, "concern": critique} for sid, s, critique in disputed}
        disputed = []
    return Command(
        goto=[_send(state, sid, s, brief, critique) for sid, s, critique in disputed] or "report_assembler",
        update={
            "report_sections": settled,
            "supervisor_retry_count": rewrites + 1 if disputed else rewrites,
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
    parts += [f"## {s['title']}\n\n{_clean(s['title'], s['content'], sources)}" for s in sections]
    if sources:
        parts.append("## Sources\n\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(sources, 1)))
    return "\n\n".join(parts)


def _clean(title: str, content: str, sources: list[str]) -> str:
    """Drop a repeated section title, number citations made by name, and remove those that point nowhere."""
    first, _, rest = content.strip().partition("\n")
    if first[:1] in "#*" and first.strip("#* ").lower() == title.strip().lower():
        content = rest.strip()
    content = re.sub(r"【(\d{1,3})[^】]*】", r"[\1]", content)  # how gpt-oss sometimes cites
    content = re.sub(r"(?<=\d) %", "%", content)
    content = re.sub(r" ?\(F\d+\)", "", content)  # a figure's internal name
    for i, source in enumerate(sources, 1):
        content = re.sub(rf"[\[【]{re.escape(source)}[\]】](?!\()", f"[{i}]", content, flags=re.IGNORECASE)
    return re.sub(
        r" ?\[(\d{1,3})\](?!\()", lambda m: m[0] if 1 <= int(m[1]) <= len(sources) else "", content
    ).strip()
