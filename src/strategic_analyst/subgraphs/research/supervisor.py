"""
Research supervisor.

  research_supervisor    turns any follow-up request into tasks, then fans tasks out with Send()
  supervisor_review      checks each new finding; sends weak ones back with a critique
  discovery_synthesiser  writes the summary shown at gate 2
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Literal

from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore
from langgraph.types import Command, Send

from strategic_analyst.configuration import AgentConfiguration, resolve_user_id
from strategic_analyst.llm import get_llm
from strategic_analyst.memory import remember
from strategic_analyst.prompts import (
    DISCOVERY_SYNTHESIS_PROMPT,
    FOLLOW_UP_PROMPT,
    SUPERVISOR_REVIEW_PROMPT,
)
from strategic_analyst.schemas import AgentState, FollowUpTasks, SupervisorDiscoveries, SupervisorReview
from strategic_analyst.tools.base import available_sources, describe_sources


def _send(state: AgentState, task: dict, critique: str = "", retry: int = 0) -> Send:
    context = [state.get("client_brief") or "", *(c["content"] for c in state["retrieved_context"][:3])]
    return Send(
        "task_agent",
        {
            "task_id": task["task_id"],
            "question": task["question"],
            "data_sources": task["data_sources"],
            "context": "\n\n".join(c for c in context if c),
            "retry_count": retry,
            "supervisor_critique": critique,
            "user_id": state["user_id"],
            "messages": [],
        },
    )


async def research_supervisor(state: AgentState, config: RunnableConfig, store: BaseStore) -> Command:
    """Dispatch every task that has no approved finding yet."""
    tasks = list(state["research_tasks"])

    if state.get("follow_up"):
        workspace_id = AgentConfiguration.from_runnable_config(config).workspace_id
        extra: FollowUpTasks = await (
            get_llm("primary")
            .with_structured_output(FollowUpTasks)
            .ainvoke(
                [
                    {
                        "role": "system",
                        "content": FOLLOW_UP_PROMPT.format(
                            query=state["query"],
                            summary=state["supervisor_summary"],
                            available_sources=describe_sources(workspace_id),
                        ),
                    },
                    {"role": "user", "content": state["follow_up"]},
                ]
            )
        )
        allowed = available_sources(workspace_id)
        for i, task in enumerate(extra.tasks[:3], len(tasks) + 1):
            tasks.append(
                {
                    **task.model_dump(),
                    "task_id": f"task_{i}",
                    "data_sources": [s for s in task.data_sources if s in allowed],
                    "dependencies": [],
                }
            )

    findings = state["research_findings"]
    pending = [t for t in tasks if not findings.get(t["task_id"], {}).get("approved")]
    return Command(
        goto=[_send(state, t) for t in pending] or "discovery_synthesiser",
        update={
            "research_tasks": tasks,
            "follow_up": "",
            "current_phase": "research",
            "messages": [
                {"role": "assistant", "content": f"Researching {len(pending)} task(s) in parallel."}
            ],
        },
    )


async def supervisor_review(
    state: AgentState, config: RunnableConfig, store: BaseStore
) -> Command[Literal["task_agent", "discovery_synthesiser"]]:
    """Review findings that are not approved yet. After the retry limit, accept what there is."""
    findings = state["research_findings"]
    retry = state.get("supervisor_retry_count", 0)
    pending = [t for t in state["research_tasks"] if not findings.get(t["task_id"], {}).get("approved")]

    if retry >= AgentConfiguration.from_runnable_config(config).max_supervisor_retries:
        return Command(goto="discovery_synthesiser")

    llm = get_llm("primary", temperature=0.0).with_structured_output(SupervisorReview)

    async def review(task: dict) -> SupervisorReview:
        finding = findings.get(task["task_id"])
        if finding is None:
            return SupervisorReview(
                task_id=task["task_id"], approved=False, critique="No finding was returned."
            )
        return await llm.ainvoke(
            [
                {"role": "system", "content": SUPERVISOR_REVIEW_PROMPT},
                {
                    "role": "user",
                    "content": f"Task question: {task['question']}\n\n"
                    f"Finding:\n{json.dumps(finding, indent=2, default=str)}",
                },
            ]
        )

    reviews = list(zip(pending, await asyncio.gather(*(review(t) for t in pending)), strict=True))
    approved = {t["task_id"]: {**findings[t["task_id"]], "approved": True} for t, r in reviews if r.approved}
    rejected = [
        _send(state, {**t, "question": r.follow_up_question or t["question"]}, r.critique, retry + 1)
        for t, r in reviews
        if not r.approved
    ]
    outcome = f"{len(approved)} accepted" + (f", {len(rejected)} sent back for more" if rejected else "")
    return Command(
        goto=rejected or "discovery_synthesiser",
        update={
            "research_findings": approved,
            "supervisor_retry_count": retry + 1 if rejected else retry,
            "messages": [{"role": "assistant", "content": f"Reviewed findings: {outcome}"}],
        },
    )


async def discovery_synthesiser(state: AgentState, config: RunnableConfig, store: BaseStore) -> dict:
    """Summarise all findings and number their sources, so report sections can cite them."""
    findings = state["research_findings"]
    memory = state["memory_context"]
    findings_text = "\n\n".join(
        f"**{tid}** (confidence: {f['confidence']}): {f['answer']}"
        + (f"\nGaps: {f['gaps']}" if f.get("gaps") else "")
        for tid, f in findings.items()
    )
    discoveries: SupervisorDiscoveries = await (
        get_llm("primary", temperature=0.2)
        .with_structured_output(SupervisorDiscoveries)
        .ainvoke(
            [
                {
                    "role": "system",
                    "content": DISCOVERY_SYNTHESIS_PROMPT.format(
                        user_profile=memory["user_profile"], user_preferences=memory["user_preferences"]
                    ),
                },
                {
                    "role": "user",
                    "content": f"Research findings to synthesise:\n\n{findings_text or 'None were found.'}",
                },
            ]
        )
    )

    today = datetime.now(UTC).date().isoformat()
    bullets = "\n".join(f"- {d}" for d in discoveries.key_discoveries)
    await remember(
        store,
        resolve_user_id(state, config),
        "episodic_memory",
        f"On {today}, researched '{state['query']}'. Key discoveries:\n{bullets}",
        "Research phase completed. Record key discoveries as dated notes.",
    )
    return {
        "supervisor_summary": discoveries.summary,
        "discoveries": discoveries.model_dump(),
        "sources": list(
            dict.fromkeys(s.strip() for f in findings.values() for s in f["sources"] if s.strip())
        ),
        "current_phase": "discoveries",
        "messages": [
            {"role": "assistant", "content": f"{discoveries.summary}\n\n**Key discoveries:**\n{bullets}"}
        ],
    }
