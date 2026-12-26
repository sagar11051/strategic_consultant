"""
Runs the research graph for the dashboard.

A run is a background task that streams the graph until it finishes or reaches a gate. At a gate it
stops, the question is stored on the run, and `answer` resumes the graph from its checkpoint.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from langgraph.types import Command
from sqlalchemy import select, update
from sqlalchemy.orm import selectinload

from strategic_analyst.memory import NAMESPACE_TYPES, get_memory, locate, write_memory
from strategic_analyst.workspace.briefs import client_brief
from strategic_analyst.workspace.db import session
from strategic_analyst.workspace.models import (
    Activity,
    Client,
    Draft,
    MemorySnapshot,
    Order,
    Report,
    Run,
    RunEvent,
    User,
)

logger = logging.getLogger(__name__)

RESTARTED = "The server restarted during this run."
_GATES = {
    "Review Research Plan": "plan",
    "Review Research Discoveries": "discoveries",
    "Review Final Report": "report",
}


def describe_step(node: str, update_: dict[str, Any]) -> tuple[str, str] | None:
    """(title, detail) for the run's timeline, or None for steps not worth showing."""
    match node:
        case "context_loader":
            found = len(update_["retrieved_context"])
            return (
                "Read your profile and the client record",
                f"{found} document {'extract' if found == 1 else 'extracts'} found" if found else "",
            )
        case "planner_agent":
            return "Drafted a research plan", f"{len(update_['research_tasks'])} questions"
        case "task_agent":
            finding = next(iter(update_["research_findings"].values()))
            return f"Answered: {finding['question']}", f"Confidence: {finding['confidence']}"
        case "supervisor_review":
            outcome = update_["messages"][-1]["content"].removeprefix("Reviewed findings: ")
            return "Supervisor checked the answers", outcome
        case "discovery_synthesiser":
            return "Summarised the findings", f"{len(update_['sources'])} sources"
        case "report_supervisor":
            return "Planned the report", update_["report_title"]
        case "writer_agent":
            return f"Wrote: {next(iter(update_['report_sections'].values()))['title']}", ""
        case "report_assembler":
            return "Assembled the draft", ""
        case "save_report_node":
            return "Saved the report", ""
    return None


class RunService:
    def __init__(self, graph: CompiledStateGraph, store: BaseStore) -> None:
        self._graph, self._store = graph, store
        self._tasks: dict[str, asyncio.Task] = {}

    # ── Memory ───────────────────────────────────────────────────────────────

    async def restore_memory(self, user: User) -> None:
        """Refill the store from saved versions, or start a new user's profile from their account."""
        async with session() as s:
            for ns in NAMESPACE_TYPES:
                namespace, key, _ = locate(user.id, ns)
                if await self._store.aget(namespace, key) is not None:
                    continue
                saved = await s.scalar(
                    select(MemorySnapshot)
                    .where(MemorySnapshot.user_id == user.id, MemorySnapshot.namespace == ns)
                    .order_by(MemorySnapshot.id.desc())
                    .limit(1)
                )
                if saved:
                    await write_memory(self._store, user.id, ns, saved.content)
                elif ns == "user_profile":
                    role = f"\nRole: {user.role_title}" if user.role_title else ""
                    await write_memory(self._store, user.id, ns, f"Name: {user.name}{role}")
                elif ns == "company_profile":
                    await write_memory(self._store, user.id, ns, f"Company: {user.workspace.name}")

    async def read_memory(self, user: User) -> dict[str, str]:
        await self.restore_memory(user)
        return {ns: await get_memory(self._store, user.id, ns) for ns in NAMESPACE_TYPES}

    async def edit_memory(self, user: User, ns: str, content: str, reason: str) -> None:
        await self.restore_memory(user)
        await write_memory(self._store, user.id, ns, content)
        await self._snapshot_memory(user.id, reason)

    async def _snapshot_memory(self, user_id: str, reason: str) -> None:
        async with session() as s:
            for ns in NAMESPACE_TYPES:
                content = await get_memory(self._store, user_id, ns)
                last = await s.scalar(
                    select(MemorySnapshot.content)
                    .where(MemorySnapshot.user_id == user_id, MemorySnapshot.namespace == ns)
                    .order_by(MemorySnapshot.id.desc())
                    .limit(1)
                )
                if content != last:
                    s.add(MemorySnapshot(user_id=user_id, namespace=ns, content=content, reason=reason))

    # ── Lifecycle ────────────────────────────────────────────────────────────

    async def recover(self) -> None:
        """After a restart nothing is running, and paused runs survive only if checkpoints did."""
        async with session() as s:
            runs = list(await s.scalars(select(Run).where(Run.status.in_(["running", "awaiting_review"]))))
            for run in runs:
                state = await self._graph.aget_state(self._config(run))
                if run.status == "running" or not state.next:
                    run.status, run.error, run.gate = "failed", RESTARTED, None

            # Caught halfway through leaving the building: nobody knows whether it arrived.
            for order in await s.scalars(select(Order).where(Order.status == "delivering")):
                order.status = "delivery_failed"
                order.delivery_note = (
                    "The server stopped while sending this order. Trying again is safe if the "
                    "transport system honours the Idempotency-Key header."
                )
            for draft in await s.scalars(select(Draft).where(Draft.status == "sending")):
                draft.status, draft.approved_by = "draft", ""
                if draft.client_id:
                    s.add(
                        Activity(
                            workspace_id=draft.workspace_id,
                            client_id=draft.client_id,
                            kind="notice",
                            body=f"The server stopped while sending “{draft.subject}”. "
                            "Check your sent mail before approving it again.",
                        )
                    )

    async def start(self, run: Run, user: User) -> None:
        """Start a run, or restart a failed one from its last checkpoint if there is one."""
        await self.restore_memory(user)
        state = await self._graph.aget_state(self._config(run))
        if state.next:
            self._launch(run, None)
            return
        brief = ""
        if run.client_id:
            async with session() as s:
                client = await s.get(Client, run.client_id, options=[selectinload(Client.contacts)])
                brief = await client_brief(s, client) if client else ""
        self._launch(
            run,
            {
                "user_id": user.id,
                "query": run.query,
                "session_id": run.id,
                "user_name": user.name,
                "user_role": user.role_title,
                "company_name": user.workspace.name,
                "client_brief": brief,
            },
        )

    async def answer(self, run_id: str, response: dict, note: str) -> bool:
        """Resume a paused run. Returns False if someone else has already answered."""
        async with session() as s:
            claimed = await s.execute(
                update(Run)
                .where(Run.id == run_id, Run.status == "awaiting_review")
                .values(status="running", gate=None)
            )
            if claimed.rowcount == 0:
                return False
            s.add(RunEvent(run_id=run_id, kind="person", title=note))
            run = await s.get(Run, run_id)
        self._launch(run, Command(resume=[response]))
        return True

    async def shutdown(self) -> None:
        for task in self._tasks.values():
            task.cancel()
        await asyncio.gather(*self._tasks.values(), return_exceptions=True)

    async def wait(self, run_id: str) -> None:
        """Until the run pauses or finishes. For tests."""
        if task := self._tasks.get(run_id):
            await task

    # ── Internals ────────────────────────────────────────────────────────────

    def _config(self, run: Run) -> dict:
        return {
            "configurable": {
                "thread_id": run.id,
                "user_id": run.user_id,
                "session_id": run.id,
                "workspace_id": run.workspace_id,
            }
        }

    def _launch(self, run: Run, graph_input: Any) -> None:
        task = asyncio.create_task(self._drive(run, graph_input))
        self._tasks[run.id] = task
        task.add_done_callback(lambda _: self._tasks.pop(run.id, None))

    async def _drive(self, run: Run, graph_input: Any) -> None:
        config = self._config(run)
        try:
            async for _, chunk in self._graph.astream(
                graph_input, config, stream_mode="updates", subgraphs=True
            ):
                for node, node_update in chunk.items():
                    if node != "__interrupt__" and node_update:
                        await self._record_step(run.id, node, node_update)
            state = await self._graph.aget_state(config)
            if state.interrupts:
                await self._pause(run, state.interrupts[0].value[0], state.values)
            else:
                await self._finish(run, state.values)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Run %s failed", run.id)
            message = f"{type(exc).__name__}: {exc}"[:500]
            async with session() as s:
                await s.execute(update(Run).where(Run.id == run.id).values(status="failed", error=message))
                s.add(RunEvent(run_id=run.id, kind="error", title="The run stopped", detail=message))
        await self._snapshot_memory(run.user_id, f"Research: {run.query}"[:300])

    async def _record_step(self, run_id: str, node: str, node_update: dict) -> None:
        async with session() as s:
            if phase := node_update.get("current_phase"):
                await s.execute(update(Run).where(Run.id == run_id).values(phase=phase))
            if step := describe_step(node, node_update):
                s.add(RunEvent(run_id=run_id, kind="step", title=step[0][:300], detail=step[1]))

    async def _pause(self, run: Run, request: dict, values: dict) -> None:
        kind = _GATES[request["action_request"]["action"]]
        gate: dict[str, Any] = {"kind": kind, **request["action_request"]["args"]}
        if kind == "plan":
            gate["outline"] = values["plan_outline"]
        elif kind == "report":
            gate |= {"title": values["report_title"], "draft": values["report_draft"]}
        async with session() as s:
            await s.execute(update(Run).where(Run.id == run.id).values(status="awaiting_review", gate=gate))

    async def _finish(self, run: Run, values: dict) -> None:
        saved = values.get("report_metadata")
        async with session() as s:
            row = await s.get(Run, run.id)
            row.phase = "end"
            if not saved:
                row.status = "cancelled"
                return
            author = await s.get(User, run.user_id)
            await s.merge(
                Report(
                    id=saved["id"],
                    workspace_id=run.workspace_id,
                    client_id=run.client_id,
                    run_id=run.id,
                    title=saved["title"][:300],
                    summary=saved["executive_summary"],
                    content=values["final_report"],
                    tags=saved["topic_tags"],
                    author=author.name,
                )
            )
            row.status, row.report_id = "completed", saved["id"]
            if run.client_id:
                s.add(
                    Activity(
                        workspace_id=run.workspace_id,
                        client_id=run.client_id,
                        kind="report",
                        body=f"Report saved: {saved['title']}",
                        ref_id=saved["id"],
                        author=author.name,
                    )
                )
