"""
Three points where the graph stops and waits for a person.

Each gate interrupts with an Agent Inbox request and routes on the reply.

Gate 1  hitl_plan_gate        accept → research    edit → research with the edited tasks
                              respond → re-plan    ignore → end
Gate 2  hitl_discovery_gate   accept → report      respond → more research    ignore → end
Gate 3  hitl_final_gate       accept → save        edit → re-assemble with the edited sections
                              respond "re-plan: …" → planner
                              respond "format: markdown|pdf|json" → same gate, new format
                              respond with anything else ("re-research: …" is optional) → more research
                              ignore → end

Feedback is written to user_preferences, so the next plan starts closer to what the user wants.
"""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore
from langgraph.types import Command, interrupt

from strategic_analyst.configuration import resolve_user_id
from strategic_analyst.memory import remember
from strategic_analyst.schemas import RESET, AgentState, ResearchTask

FORMATS = ("markdown", "pdf", "json")


def _ask(action: str, args: dict, description: str, allow_edit: bool) -> tuple[str, Any]:
    """Pause the graph. Returns (response type, response args) once someone answers."""
    request = {
        "action_request": {"action": action, "args": args},
        "config": {
            "allow_ignore": True,
            "allow_respond": True,
            "allow_edit": allow_edit,
            "allow_accept": True,
        },
        "description": description,
    }
    response = interrupt([request])[0]
    return response.get("type", "ignore"), response.get("args")


def _edited(args: Any, key: str) -> Any:
    """Agent Inbox nests edits as {"action": ..., "args": {...}}."""
    return args.get("args", {}).get(key) if isinstance(args, dict) else None


def _end(message: str) -> Command:
    return Command(
        goto="__end__",
        update={
            "hitl_response_type": "ignore",
            "current_phase": "end",
            "messages": [{"role": "assistant", "content": message}],
        },
    )


def _more_research(request: str) -> Command:
    return Command(
        goto="research_subgraph",
        update={
            "follow_up": request,
            "hitl_response_type": "respond",
            "supervisor_retry_count": 0,
            "messages": [{"role": "user", "content": f"Please investigate further: {request}"}],
        },
    )


# ── Gate 1: research plan ─────────────────────────────────────────────────────


async def hitl_plan_gate(
    state: AgentState, config: RunnableConfig, store: BaseStore
) -> Command[Literal["planner_agent", "research_subgraph", "__end__"]]:
    tasks = state["research_tasks"]
    kind, args = _ask(
        "Review Research Plan",
        {"research_tasks": tasks},
        f"{state['research_plan']}\n\n---\n"
        "*Accept to start research • Edit to change the tasks • Respond to re-plan • Ignore to cancel*",
        allow_edit=True,
    )
    user_id = resolve_user_id(state, config)

    if kind == "accept":
        return Command(
            goto="research_subgraph",
            update={
                "plan_approved": True,
                "hitl_response_type": "accept",
                "supervisor_retry_count": 0,
                "messages": [{"role": "user", "content": "Plan approved. Start the research."}],
            },
        )

    if kind == "edit":
        edited = [
            {**ResearchTask.model_validate(t).model_dump(), "task_id": f"task_{i}"}
            for i, t in enumerate(_edited(args, "research_tasks") or tasks, 1)
        ]
        questions = "\n".join(f"- {t['question']}" for t in edited)
        await remember(
            store,
            user_id,
            "user_preferences",
            "The user edited a research plan. Original questions:\n"
            + "\n".join(f"- {t['question']}" for t in tasks)
            + f"\nTheir version:\n{questions}",
            "User edited one research plan. Only a lasting way of working belongs in the profile.",
        )
        # The user has already said exactly what they want, so their list runs as written.
        return Command(
            goto="research_subgraph",
            update={
                "research_tasks": edited,
                "plan_approved": True,
                "hitl_response_type": "edit",
                "supervisor_retry_count": 0,
                "messages": [{"role": "user", "content": f"Research these tasks instead:\n{questions}"}],
            },
        )

    if kind == "respond":
        feedback = str(args or "").strip()
        await remember(
            store,
            user_id,
            "user_preferences",
            f"User feedback on a research plan: {feedback}",
            "User gave feedback on a research plan. Update research style preferences.",
        )
        return Command(
            goto="planner_agent",
            update={
                "hitl_response_type": "respond",
                "messages": [{"role": "user", "content": f"Revise the research plan: {feedback}"}],
            },
        )

    return _end("Research cancelled.")


# ── Gate 2: discoveries ───────────────────────────────────────────────────────


async def hitl_discovery_gate(
    state: AgentState, config: RunnableConfig, store: BaseStore
) -> Command[Literal["research_subgraph", "report_subgraph", "__end__"]]:
    findings = state["research_findings"]
    preview = "\n\n".join(
        f"**{f.get('question', tid)}** {str(f.get('answer', ''))[:400]}" for tid, f in findings.items()
    )
    kind, args = _ask(
        "Review Research Discoveries",
        {"discoveries": state.get("discoveries") or {}, "findings": findings},
        f"# Research discoveries\n\n{state['supervisor_summary']}\n\n## Findings\n{preview}\n\n---\n"
        "*Accept to write the report • Respond to ask for more research • Ignore to end*",
        allow_edit=False,
    )

    if kind == "accept":
        return Command(
            goto="report_subgraph",
            update={
                "hitl_response_type": "accept",
                "current_phase": "reporting",
                "supervisor_retry_count": 0,
                "messages": [{"role": "user", "content": "Findings approved. Write the report."}],
            },
        )

    if kind == "respond":
        request = str(args or "").strip()
        await remember(
            store,
            resolve_user_id(state, config),
            "user_preferences",
            f"User asked for deeper research on: {request}",
            "User asked a follow-up on one topic. Only a lasting way of working belongs in the profile.",
        )
        return _more_research(request)

    return _end("Session ended without a report.")


# ── Gate 3: final report ──────────────────────────────────────────────────────


async def hitl_final_gate(
    state: AgentState, config: RunnableConfig, store: BaseStore
) -> Command[
    Literal[
        "save_report_node",
        "report_subgraph",
        "research_subgraph",
        "planner_agent",
        "hitl_final_gate",
        "__end__",
    ]
]:
    draft = state["report_draft"]
    report_format = state.get("report_format") or "pdf"
    kind, args = _ask(
        "Review Final Report",
        {"report_sections": state["report_sections"]},
        f"**Format:** {report_format}\n\n---\n\n{draft}\n\n---\n"
        "*Accept to save • Edit sections • Respond with a question, `re-plan: …`, or "
        "`format: markdown/pdf/json` • Ignore to end without saving*",
        allow_edit=True,
    )
    user_id = resolve_user_id(state, config)

    if kind == "accept":
        await remember(
            store,
            user_id,
            "user_preferences",
            f"User approved a report in {report_format} format titled '{state.get('report_title', '')}'.",
            "User approved a report in this format.",
        )
        return Command(
            goto="save_report_node",
            update={
                "hitl_response_type": "accept",
                "final_report": draft,
                "current_phase": "final",
                "messages": [{"role": "user", "content": "Report approved. Save it."}],
            },
        )

    if kind == "edit":
        sections = state["report_sections"]
        changes = {
            sid: {**sections[sid], **new, "concern": ""}
            for sid, new in (_edited(args, "report_sections") or {}).items()
            if sid in sections
        }
        changed = "\n\n".join(f"## {s['title']}\n{s['content']}" for s in changes.values())
        await remember(
            store,
            user_id,
            "user_preferences",
            f"The user rewrote these report sections:\n\n{changed[:4000]}",
            "User edited report sections. Only a lasting preference on style belongs in the profile.",
        )
        return Command(
            goto="report_subgraph",
            update={
                "report_sections": changes,
                "hitl_response_type": "edit",
                "messages": [{"role": "user", "content": "I edited some sections. Re-assemble the report."}],
            },
        )

    if kind == "respond":
        feedback = str(args or "").strip()
        command, _, rest = feedback.partition(":")
        command, rest = command.strip().lower(), rest.strip()

        if command == "format" and rest.lower() in FORMATS:
            return Command(
                goto="hitl_final_gate",
                update={"report_format": rest.lower(), "hitl_response_type": "respond"},
            )

        await remember(
            store,
            user_id,
            "user_preferences",
            f"User feedback on a finished report draft: {feedback}",
            "User gave feedback on a report. Update report and research preferences.",
        )
        if command == "re-plan":
            return Command(
                goto="planner_agent",
                update={
                    "hitl_response_type": "respond",
                    "report_sections": {RESET: True},
                    "messages": [{"role": "user", "content": f"Start again with a new direction: {rest}"}],
                },
            )
        return _more_research(rest if command == "re-research" else feedback)

    return _end("Session ended without saving.")
