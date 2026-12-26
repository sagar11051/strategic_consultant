"""
Last step of a finished session: write down what should outlive it.

  episodic_memory   what was asked and answered, with the date
  user_profile      what the user said about themselves and their projects
  company_profile   what the user said about their own company

`user_preferences` is not touched here. The gates update it the moment someone gives feedback.
"""

from __future__ import annotations

import asyncio
from datetime import date

from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore

from strategic_analyst.configuration import resolve_user_id
from strategic_analyst.memory import remember
from strategic_analyst.prompts import SESSION_REVIEW_PROMPT, SESSION_REVIEW_REASON
from strategic_analyst.schemas import AgentState


async def memory_writer(state: AgentState, config: RunnableConfig, store: BaseStore) -> dict:
    user_id = resolve_user_id(state, config)
    today = date.today().isoformat()
    report = state["report_metadata"]
    session = SESSION_REVIEW_PROMPT.format(
        query=state["query"],
        notes=state.get("client_brief") or "None.",
        said="\n".join(f"- {m.content}" for m in state["messages"] if m.type == "human"),
    )
    await asyncio.gather(
        remember(
            store,
            user_id,
            "episodic_memory",
            f"On {today}, completed a research session on '{state['query']}'. "
            f"Report: '{report['title']}'. {report['executive_summary']}",
            f"Session completed on {today}. Add its outcome.",
        ),
        *(
            remember(store, user_id, profile, session, SESSION_REVIEW_REASON.format(subject=subject))
            for profile, subject in (
                ("user_profile", "themselves and their projects"),
                ("company_profile", "the company they work for"),
            )
        ),
    )
    return {"current_phase": "end"}
