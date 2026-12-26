"""
Saves an approved report.

  1. Extract metadata (title, tags, summary) with the utility model.
  2. If Supabase is connected: store the report and embed its chunks, so later research can find it.
  3. Add the session to episodic memory.

The workspace keeps its own copy from the finished run, so a Supabase failure never loses a report.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import UTC, datetime

from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore

from strategic_analyst.configuration import resolve_user_id
from strategic_analyst.llm import get_llm
from strategic_analyst.memory import remember
from strategic_analyst.prompts import REPORT_METADATA_SYSTEM_PROMPT
from strategic_analyst.schemas import AgentState, ReportMetadata
from strategic_analyst.settings import get_settings
from strategic_analyst.tools.rag_tool import embed, get_supabase

logger = logging.getLogger(__name__)
_CHUNK_WORDS = 500


async def save_report_node(state: AgentState, config: RunnableConfig, store: BaseStore) -> dict:
    report = state["final_report"]
    user_id = resolve_user_id(state, config)

    metadata: ReportMetadata = await (
        get_llm("utility", temperature=0.0)
        .with_structured_output(ReportMetadata)
        .ainvoke(
            [
                {"role": "system", "content": REPORT_METADATA_SYSTEM_PROMPT},
                {"role": "user", "content": f"Extract metadata from this report:\n\n{report[:12_000]}"},
            ]
        )
    )
    # Derived from the content, so saving the same report twice updates one record.
    report_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{state['session_id']}:{report}"))
    title = state.get("report_title") or metadata.title
    saved = {**metadata.model_dump(), "title": title, "id": report_id, "indexed": False}

    if get_settings().has_documents and not get_settings().demo:
        try:
            await _save_to_supabase(state, saved, user_id)
            saved["indexed"] = True
        except Exception:
            logger.exception("Report %s could not be saved to Supabase", report_id)

    today = datetime.now(UTC).date().isoformat()
    await remember(
        store,
        user_id,
        "episodic_memory",
        f"On {today}, completed a research session. Report: '{title}'. {metadata.executive_summary}",
        f"Session completed on {today}. Add it to episodic memory.",
    )
    return {
        "report_metadata": saved,
        "current_phase": "end",
        "messages": [{"role": "assistant", "content": f"Report saved: **{title}**"}],
    }


async def _save_to_supabase(state: AgentState, saved: dict, user_id: str) -> None:
    chunks = chunk_text(state["final_report"])
    # Embed first: if that fails, no half-indexed report is left behind.
    embeddings = await asyncio.gather(*(embed(c) for c in chunks))
    record = {
        "id": saved["id"],
        "user_id": user_id,
        "session_id": state["session_id"],
        "title": saved["title"],
        "content": state["final_report"],
        "format": state["report_format"],
        "topic_tags": saved["topic_tags"],
        "project_name": saved["project_name"],
        "executive_summary": saved["executive_summary"],
        "frameworks_used": saved["frameworks_used"],
        "metadata": {"sources": state.get("sources") or []},
    }
    rows = [
        {
            "id": str(uuid.uuid5(uuid.UUID(saved["id"]), str(i))),
            "report_id": saved["id"],
            "user_id": user_id,
            "content": text,
            "embedding": vector,
            "chunk_index": i,
        }
        for i, (text, vector) in enumerate(zip(chunks, embeddings, strict=True))
    ]

    def write() -> None:
        client = get_supabase()
        client.table("reports").upsert(record).execute()
        client.table("report_chunks").upsert(rows).execute()

    await asyncio.to_thread(write)


def chunk_text(text: str, size: int = _CHUNK_WORDS) -> list[str]:
    """Split on blank lines into chunks of about `size` words, so paragraphs and tables stay whole."""
    chunks: list[str] = []
    current: list[str] = []
    words = 0
    for block in text.split("\n\n"):
        count = len(block.split())
        if current and words + count > size:
            chunks.append("\n\n".join(current))
            current, words = [], 0
        current.append(block)
        words += count
    if current:
        chunks.append("\n\n".join(current))
    return [c for c in chunks if c.strip()]
