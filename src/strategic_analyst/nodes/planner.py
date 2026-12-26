"""Turns the question, memory, and context into a structured research plan, then hands it to gate 1."""

from __future__ import annotations

from typing import Literal

from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore
from langgraph.types import Command

from strategic_analyst.configuration import AgentConfiguration
from strategic_analyst.llm import get_llm
from strategic_analyst.prompts import PLANNER_SYSTEM_PROMPT
from strategic_analyst.schemas import RESET, AgentState, ResearchPlan
from strategic_analyst.tools.base import available_sources, describe_sources

_PRIORITY = {"high": "[HIGH]", "medium": "[MED]", "low": "[LOW]"}


async def planner_agent(
    state: AgentState, config: RunnableConfig, store: BaseStore
) -> Command[Literal["hitl_plan_gate"]]:
    """Plan, or re-plan: feedback given at a gate arrives as messages and is read here."""
    workspace_id = AgentConfiguration.from_runnable_config(config).workspace_id
    context = "\n\n".join(c["content"] for c in state["retrieved_context"][:5])

    messages: list = [
        {
            "role": "system",
            "content": PLANNER_SYSTEM_PROMPT.format(
                **state["memory_context"],
                client_brief=state.get("client_brief") or "No client selected.",
                retrieved_context=context or "No internal context retrieved yet.",
                available_sources=describe_sources(workspace_id),
            ),
        },
        *state["messages"],
    ]
    # After feedback at a gate the last message is the person's. Otherwise this is a new question.
    if not state["messages"] or state["messages"][-1].type != "human":
        messages.append({"role": "user", "content": f"Please create a research plan for: {state['query']}"})

    plan: ResearchPlan = await get_llm("primary").with_structured_output(ResearchPlan).ainvoke(messages)

    allowed = available_sources(workspace_id)
    tasks = []
    # The model names the limit the user set, and this holds it to that.
    for i, task in enumerate(plan.tasks[: max(1, plan.question_limit)], 1):
        data = task.model_dump()
        data["task_id"] = f"task_{i}"  # the model may repeat ids, and findings are keyed by them
        data["data_sources"] = [s for s in task.data_sources if s in allowed]
        tasks.append(data)

    plan_markdown = format_plan(plan, tasks)
    return Command(
        goto="hitl_plan_gate",
        update={
            "research_plan": plan_markdown,
            "plan_outline": plan.model_dump(exclude={"tasks", "question_limit"}),
            "research_tasks": tasks,
            "research_findings": {RESET: True},
            "sources": [],
            "current_phase": "planning",
            "messages": [{"role": "assistant", "content": f"Research plan for review:\n\n{plan_markdown}"}],
        },
    )


def format_plan(plan: ResearchPlan, tasks: list[dict]) -> str:
    lines = [
        f"# Research Plan: {plan.title}",
        f"\n**Objective:** {plan.objective}",
        f"\n**Background:** {plan.background}",
        f"\n**Expected deliverable:** {plan.expected_deliverable}",
    ]
    if plan.frameworks:
        lines.append(f"\n**Frameworks:** {', '.join(plan.frameworks)}")
    lines.append("\n## Research tasks\n")
    for task in tasks:
        sources = ", ".join(task["data_sources"]) or "context only"
        lines.append(f"- {_PRIORITY[task['priority']]} **{task['task_id']}**: {task['question']} ({sources})")
    return "\n".join(lines)
