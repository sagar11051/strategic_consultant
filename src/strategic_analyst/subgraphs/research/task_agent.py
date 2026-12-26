"""
Research worker, started once per task through Send().

It searches with the tools its task was approved for, then writes up a structured ResearchFinding,
which merges into AgentState.research_findings under its task_id.
"""

from __future__ import annotations

import logging

from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore

from strategic_analyst.llm import BAD_REPLY, get_llm
from strategic_analyst.prompts import FINDING_EXTRACTION_PROMPT, TASK_AGENT_SYSTEM_PROMPT
from strategic_analyst.schemas import ResearchFinding
from strategic_analyst.tools.base import tools_for_sources
from strategic_analyst.tools.loop import run_tool_loop

logger = logging.getLogger(__name__)

_MAX_ITERATIONS = 8


async def task_agent(state: dict, config: RunnableConfig, store: BaseStore) -> dict:
    task_id, question = state["task_id"], state["question"]
    critique = state.get("supervisor_critique")
    tools = tools_for_sources(state["data_sources"])

    system = TASK_AGENT_SYSTEM_PROMPT.format(
        task_id=task_id,
        question=question,
        data_sources=", ".join(state["data_sources"]) or "the context below only",
        context=state.get("context") or "None.",
        retry_info=f"\nSUPERVISOR CRITIQUE you must address:\n{critique}" if critique else "",
    )
    session = await run_tool_loop(
        get_llm("primary").bind_tools(tools, tool_choice="required"),
        tools,
        [{"role": "system", "content": system}, {"role": "user", "content": question}],
        store=store,
        user_id=state["user_id"],
        config=config,
        max_iterations=_MAX_ITERATIONS,
    )

    try:
        finding: ResearchFinding = await (
            get_llm("primary", temperature=0.0)
            .with_structured_output(ResearchFinding)
            .ainvoke(
                [
                    {"role": "system", "content": FINDING_EXTRACTION_PROMPT.format(task_id=task_id)},
                    {"role": "user", "content": f"Question: {question}\n\nSession:\n{session.transcript()}"},
                ]
            )
        )
    except BAD_REPLY:
        # One unreadable reply must not end the run. The supervisor sees no finding and sends it again.
        logger.exception("No readable finding for %s", task_id)
        return {}
    return {
        "research_findings": {task_id: {**finding.model_dump(), "task_id": task_id, "question": question}}
    }
