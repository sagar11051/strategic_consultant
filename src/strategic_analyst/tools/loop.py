"""The tool-calling loop shared by research and writer agents."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.store.base import BaseStore

from strategic_analyst.memory import get_memory, update_memory

_REPEAT = (
    "This returned exactly what an earlier call returned, so there is nothing more here. "
    "Search for something different, or finish with what you have."
)


@dataclass
class LoopResult:
    messages: list = field(default_factory=list)
    text: str = ""  # longest prose the model wrote
    done_summary: str = ""

    def transcript(self, limit_per_result: int = 6000) -> str:
        """The session as text, for structured extraction."""
        parts = []
        for m in self.messages:
            if isinstance(m, dict):
                if m["role"] == "tool":
                    parts.append(f"[Tool result]: {m['content'][:limit_per_result]}")
                continue
            if m.content:
                parts.append(f"[Analyst]: {m.content}")
            for call in getattr(m, "tool_calls", None) or []:
                if call["name"] != "Done":
                    parts.append(f"[Tool call]: {call['name']} {call['args']}")
        if self.done_summary:
            parts.append(f"[Analyst's answer]: {self.done_summary}")
        return "\n".join(parts) or "No research was conducted."


async def _run_tool(
    call: dict, tools: dict[str, BaseTool], store: BaseStore, user_id: str, config: RunnableConfig
) -> str:
    name, args = call["name"], call["args"]
    if name not in tools:
        return f"There is no tool called '{name}'."
    try:
        # Memory tools need the store and the user, which the model must not choose.
        if name == "memory_search_tool":
            return await get_memory(store, user_id, args["namespace_type"])
        if name == "write_memory_tool":
            await update_memory(
                store, user_id, args["namespace_type"], args["context"], args["update_reason"]
            )
            return "Memory updated."
        return str(await tools[name].ainvoke(args, config))
    except Exception as exc:
        return f"Tool error ({name}): {exc}"


async def run_tool_loop(
    llm: Any,
    tools: list[BaseTool],
    messages: list,
    *,
    store: BaseStore,
    user_id: str,
    config: RunnableConfig,
    max_iterations: int,
) -> LoopResult:
    """Call the model until it calls Done, stops calling tools, or runs out of turns."""
    by_name = {t.name: t for t in tools}
    result = LoopResult(messages=[])
    history = list(messages)
    seen: set[str] = set()

    for _ in range(max_iterations):
        response = await llm.ainvoke(history)
        history.append(response)
        result.messages.append(response)
        if response.content and len(response.content) > len(result.text):
            result.text = response.content

        calls = response.tool_calls
        if not calls:
            break
        done = next((c for c in calls if c["name"] == "Done"), None)
        if done:
            result.done_summary = done["args"].get("summary", "")
            break

        outputs = await asyncio.gather(*(_run_tool(c, by_name, store, user_id, config) for c in calls))
        # A small source gives the same answer to every phrasing. Say so, or the model keeps asking.
        # A repeated error is left alone: a failed search does not mean the answer is missing.
        outputs = [_REPEAT if o in seen else o for o in outputs]
        seen.update(o for o in outputs if not o.startswith("Tool error"))
        replies = [
            {"role": "tool", "content": out, "tool_call_id": c["id"]}
            for c, out in zip(calls, outputs, strict=True)
        ]
        history.extend(replies)
        result.messages.extend(replies)

    return result
