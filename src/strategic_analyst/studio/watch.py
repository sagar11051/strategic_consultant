"""
Turns what the graph does into events the studio can store and draw.

Node starts and finishes come from LangGraph's `tasks` stream. Model and tool calls come through
callbacks, which carry the node that made them. Nothing in the graph knows it is being watched.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from strategic_analyst.schemas import RESET
from strategic_analyst.server.runs import describe_step

Record = Callable[[str, dict[str, Any]], Awaitable[None]]


def plain(value: Any) -> Any:
    """Any state value as JSON."""
    if isinstance(value, BaseMessage):
        calls = [
            {"name": c["name"], "args": plain(c["args"])} for c in getattr(value, "tool_calls", None) or []
        ]
        return {"role": value.type, "content": plain(value.content)} | (
            {"tool_calls": calls} if calls else {}
        )
    if isinstance(value, BaseModel):
        return plain(value.model_dump())
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items() if k != RESET}
    if isinstance(value, list | tuple | set):
        return [plain(v) for v in value]
    return value if isinstance(value, str | int | float | bool | None) else str(value)


def _filled(values: dict) -> dict:
    """Without the empty fields a new question resets."""
    return {k: v for k, v in plain(values).items() if v not in ("", [], {}, None)}


def node_event(namespace: tuple[str, ...], task: dict) -> tuple[str, dict[str, Any]] | None:
    """(kind, data) for one item of the `tasks` stream, or None when a gate is only pausing."""
    node = task["name"]
    data: dict[str, Any] = {"node": node, "task": task["id"]}
    if "input" in task:
        given = task["input"]
        # Agents started through Send() get their own small input. Other nodes get the whole state,
        # which the state view already shows.
        if isinstance(given, dict) and (label := given.get("question") or given.get("section_title")):
            data |= {"label": label, "input": _filled(given)}
        return "start", data
    if task["interrupts"]:
        return None
    if task["error"]:
        return "end", data | {"error": str(task["error"])[:500]}
    if namespace or not node.endswith("_subgraph"):  # a subgraph returns the state its nodes already gave
        result = task["result"] or {}
        title, detail = _describe(node, result)
        data |= {"title": title, "detail": detail, "output": _filled(result)}
    return "end", data


def _describe(node: str, result: dict) -> tuple[str, str]:
    try:
        return describe_step(node, result) or ("", "")
    except (KeyError, StopIteration, TypeError):  # a node that returned nothing, such as a lost finding
        return "", ""


class CallWatcher(AsyncCallbackHandler):
    """Records each model and tool call, with how long it took and what it used."""

    def __init__(self, record: Record) -> None:
        self._record = record
        self._open: dict[UUID, tuple[float, dict[str, Any]]] = {}

    def _begin(self, run_id: UUID, metadata: dict | None, **data: Any) -> None:
        # "research_subgraph:<id>|task_agent:<id>": the last part is the node making the call.
        node, _, task = (metadata or {}).get("langgraph_checkpoint_ns", "").rpartition("|")[2].partition(":")
        self._open[run_id] = (time.monotonic(), {"node": node, "task": task, **data})

    async def _finish(self, kind: str, run_id: UUID, **data: Any) -> None:
        if found := self._open.pop(run_id, None):
            started, known = found
            await self._record(kind, {**known, "seconds": round(time.monotonic() - started, 1), **data})

    async def on_chat_model_start(
        self, serialized: dict, messages: list, *, run_id: UUID, metadata: dict | None = None, **_: Any
    ) -> None:
        self._begin(run_id, metadata, model=(metadata or {}).get("ls_model_name", ""))

    async def on_llm_end(self, response: Any, *, run_id: UUID, **_: Any) -> None:
        usage = getattr(response.generations[0][0].message, "usage_metadata", None) or {}
        await self._finish(
            "model", run_id, read=usage.get("input_tokens", 0), wrote=usage.get("output_tokens", 0)
        )

    async def on_llm_error(self, error: BaseException, *, run_id: UUID, **_: Any) -> None:
        await self._finish("model", run_id, error=type(error).__name__)

    async def on_tool_start(
        self,
        serialized: dict,
        input_str: str,
        *,
        run_id: UUID,
        metadata: dict | None = None,
        inputs: dict | None = None,
        **_: Any,
    ) -> None:
        self._begin(run_id, metadata, name=serialized.get("name", ""), args=plain(inputs or {}))

    async def on_tool_end(self, output: Any, *, run_id: UUID, **_: Any) -> None:
        await self._finish("tool", run_id, result=str(getattr(output, "content", output))[:1500])

    async def on_tool_error(self, error: BaseException, *, run_id: UUID, **_: Any) -> None:
        await self._finish("tool", run_id, error=f"{type(error).__name__}: {error}"[:300])
