"""
Session start.

  context_loader  loads the four memory namespaces and searches company documents, in parallel.
                  No LLM call.
  greeting_node   opens the session using what memory knows about the user.

A session can hold several questions. A new one clears the working state but keeps the conversation and
`session_notes`, so a follow-up starts from what was already found.
"""

from __future__ import annotations

import asyncio
import logging
import uuid

from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore

from strategic_analyst.configuration import AgentConfiguration, resolve_user_id
from strategic_analyst.llm import get_llm
from strategic_analyst.memory import load_all_memory
from strategic_analyst.prompts import GREETING_REQUEST, GREETING_SYSTEM_PROMPT
from strategic_analyst.schemas import RESET, AgentState
from strategic_analyst.tools.base import available_sources
from strategic_analyst.tools.rag_tool import hybrid_search

logger = logging.getLogger(__name__)


async def context_loader(state: AgentState, config: RunnableConfig, store: BaseStore) -> dict:
    cfg = AgentConfiguration.from_runnable_config(config)
    user_id = resolve_user_id(state, config)
    query = state.get("query", "").strip()

    async def search(text: str) -> str:
        return await hybrid_search.ainvoke({"query_text": text, "limit": max(3, cfg.rag_top_k // 3)})

    variants = []
    if query and "company_db" in available_sources():
        variants = [query, f"strategic context: {query}", f"company data related to: {query}"]
    memory_context, *results = await asyncio.gather(
        load_all_memory(store, user_id), *(search(v) for v in variants), return_exceptions=True
    )
    if isinstance(memory_context, BaseException):
        raise memory_context

    chunks: dict[str, dict] = {}
    for result in results:
        if isinstance(result, BaseException):
            logger.warning("Document search failed while loading context: %s", result)
        elif result.strip():
            chunks.setdefault(result, {"content": result, "source": "company_db"})

    return {
        "user_id": user_id,
        "session_id": cfg.session_id or state.get("session_id") or str(uuid.uuid4()),
        "user_name": state.get("user_name") or "",
        "user_role": state.get("user_role") or "",
        "company_name": state.get("company_name") or "",
        "client_brief": state.get("client_brief") or "",
        "session_notes": state.get("session_notes") or "",
        "memory_context": memory_context,
        "retrieved_context": list(chunks.values()),
        "messages": [{"role": "user", "content": query}] if query else [],
        "current_phase": "init",
        "plan_approved": False,
        "supervisor_retry_count": 0,
        "research_plan": "",
        "plan_outline": {},
        "research_tasks": [],
        "research_findings": {RESET: True},
        "follow_up": "",
        "supervisor_summary": "",
        "discoveries": {},
        "sources": [],
        "report_title": "",
        "report_brief": {},
        "report_sections": {RESET: True},
        "report_draft": "",
        "final_report": "",
        "report_format": state.get("report_format") or "pdf",
        "report_metadata": {},
        "hitl_response_type": "",
    }


async def greeting_node(state: AgentState, config: RunnableConfig, store: BaseStore) -> dict:
    memory = state["memory_context"]
    greeting = await get_llm("primary", temperature=0.3).ainvoke(
        [
            {"role": "system", "content": GREETING_SYSTEM_PROMPT.format(**memory)},
            {
                "role": "user",
                # Not the whole conversation: with that in view, the model starts answering the question.
                "content": GREETING_REQUEST.format(
                    session_notes=state.get("session_notes") or "Nothing yet.",
                    query=state.get("query") or "Nothing asked yet.",
                ),
            },
        ]
    )
    return {"messages": [greeting], "current_phase": "planning"}
