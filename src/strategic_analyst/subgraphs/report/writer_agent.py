"""Section writer, started once per section through Send(). Writes into AgentState.report_sections."""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore

from strategic_analyst.llm import get_llm
from strategic_analyst.prompts import REPORT_WRITER_SYSTEM_PROMPT
from strategic_analyst.tools.base import REPORT_WRITER_TOOLS, get_tools
from strategic_analyst.tools.loop import run_tool_loop

_MAX_ITERATIONS = 6


async def writer_agent(state: dict, config: RunnableConfig, store: BaseStore) -> dict:
    title, brief, critique = state["section_title"], state["brief"], state.get("supervisor_critique")
    sources = "\n".join(f"[{i}] {s}" for i, s in enumerate(state["sources"], 1))
    system = REPORT_WRITER_SYSTEM_PROMPT.format(
        section_title=title,
        section_instructions=state["section_instructions"],
        reader=state["reader"],
        user_preferences=state["user_preferences"],
        other_sections="; ".join(t for t in brief["titles"] if t != title) or "none",
        question=brief["question"],
        answer=brief["answer"],
        figures=brief["figures"],
        sources=sources or "None. Do not cite anything.",
        critique_section=f"\nYOUR EARLIER DRAFT:\n{state['previous_draft']}\n\nCORRECT THIS AND KEEP THE REST:\n"
        f"{critique}"
        if critique
        else "",
    )
    tools = get_tools(REPORT_WRITER_TOOLS)
    session = await run_tool_loop(
        get_llm("writer", temperature=0.3).bind_tools(tools, tool_choice="auto"),
        tools,
        [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": f"Research findings:\n\n{state['findings']}\n\nWrite the section '{title}'.",
            },
        ],
        store=store,
        user_id=state["user_id"],
        config=config,
        max_iterations=_MAX_ITERATIONS,
    )
    return {
        "report_sections": {
            state["section_id"]: {
                "title": title,
                "content": session.text.strip(),
                "instructions": state["section_instructions"],
                "order": state["order"],
            }
        }
    }
