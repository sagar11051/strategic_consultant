"""
Drives the research graph for the studio, and keeps everything it does.

Three files in one folder:

  checkpoints.db   short-term memory: the state of every run after every step, written by LangGraph
  memory.db        long-term memory: the four profiles per person
  runs.db          people, runs, events, reports, and earlier versions of each profile

A run paused at a gate, stopped, or cut off by a crash picks up from its last checkpoint.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.sqlite.aio import AsyncSqliteStore
from langgraph.types import Command
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from strategic_analyst.main_graph import build_graph
from strategic_analyst.memory import load_all_memory, write_memory
from strategic_analyst.schemas import AgentState
from strategic_analyst.server.gates import Answer, gate_from
from strategic_analyst.studio.records import Base, Event, MemoryVersion, Profile, Report, Run
from strategic_analyst.studio.watch import CallWatcher, node_event, plain
from strategic_analyst.workspace.db import open_engine

logger = logging.getLogger(__name__)

CLOSED = "The studio was closed during this run. Everything up to its last finished step is saved."
STATE_FIELDS = AgentState.__annotations__.keys() | {"messages"}


class NotNow(Exception):
    """The run is not in a state that allows this. The message is for the person."""


class Studio:
    def __init__(
        self,
        sessions: async_sessionmaker[AsyncSession],
        checkpointer: AsyncSqliteSaver,
        store: AsyncSqliteStore,
    ) -> None:
        self.session = sessions.begin
        self._checkpointer, self._store = checkpointer, store
        self._graph = build_graph(store=store, checkpointer=checkpointer)
        self._tasks: dict[str, asyncio.Task] = {}

    @classmethod
    @asynccontextmanager
    async def open(cls, folder: Path) -> AsyncIterator[Studio]:
        folder.mkdir(parents=True, exist_ok=True)
        engine = open_engine(f"sqlite+aiosqlite:///{folder}/runs.db")
        async with (
            AsyncSqliteSaver.from_conn_string(str(folder / "checkpoints.db")) as checkpointer,
            AsyncSqliteStore.from_conn_string(str(folder / "memory.db")) as store,
        ):
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            await store.setup()
            studio = cls(async_sessionmaker(engine, expire_on_commit=False), checkpointer, store)
            await studio._recover()
            try:
                yield studio
            finally:
                await studio._close()
                await engine.dispose()

    async def _recover(self) -> None:
        """Nothing runs after a restart. Whatever was running can be continued."""
        async with self.session() as s:
            for run in await s.scalars(select(Run).where(Run.status == "running")):
                run.status = "stopped"
                s.add(Event(run_id=run.id, kind="stopped", data={"title": CLOSED}))

    async def _close(self) -> None:
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self._recover()

    # ── People and what is known about them ──────────────────────────────────

    async def add_profile(
        self, name: str, role: str = "", company: str = "", about: str = "", memory: dict | None = None
    ) -> Profile:
        """`memory` is what is already known, by namespace. Otherwise it starts from the other fields."""
        profile = Profile(name=name, role=role, company=company)
        async with self.session() as s:
            s.add(profile)
        first = memory or {
            "user_profile": f"Name: {name}" + (f"\nRole: {role}" if role else ""),
            "company_profile": "\n".join(filter(None, [f"Company: {company}" if company else "", about])),
        }
        for namespace, content in first.items():
            if content:
                await write_memory(self._store, profile.id, namespace, content)
        for namespace, content in (await self.memory(profile.id)).items():
            await self._keep_version(profile.id, namespace, content, "Profile created")
        return profile

    async def memory(self, profile_id: str) -> dict[str, str]:
        return await load_all_memory(self._store, profile_id)

    async def edit_memory(self, profile_id: str, namespace: str, content: str) -> None:
        await write_memory(self._store, profile_id, namespace, content)
        await self._keep_version(profile_id, namespace, content, "Edited by hand")

    async def _keep_version(
        self, profile_id: str, namespace: str, content: str, reason: str, run_id: str | None = None
    ) -> None:
        async with self.session() as s:
            s.add(
                MemoryVersion(
                    profile_id=profile_id,
                    run_id=run_id,
                    namespace=namespace,
                    content=content,
                    reason=reason[:300],
                )
            )

    # ── Runs ─────────────────────────────────────────────────────────────────

    async def start(self, profile: Profile, query: str, notes: str) -> Run:
        run = Run(profile_id=profile.id, query=query, notes=notes)
        async with self.session() as s:
            s.add(run)
            await s.flush()
            s.add(Event(run_id=run.id, kind="question", data={"title": query}))
        self._launch(run, self._question(run, profile))
        return run

    async def ask(self, run_id: str, query: str) -> None:
        """Another question in the same session. The conversation so far is still there."""
        run = await self._claim(
            run_id, ("completed", "cancelled"), "Wait until this run has finished.", query=query
        )
        async with self.session() as s:
            s.add(Event(run_id=run_id, kind="question", data={"title": query}))
            profile = await s.get(Profile, run.profile_id)
        self._launch(run, self._question(run, profile))

    async def answer(self, run_id: str, answer: Answer) -> None:
        async with self.session() as s:
            run = await s.get(Run, run_id)
            if run.status != "awaiting_review" or not run.gate:
                raise NotNow("This run is not waiting for an answer.")
            response, note = answer.resume(run.gate["kind"], "You")
        run = await self._claim(run_id, ("awaiting_review",), "This was already answered.", gate=None)
        await self._record(run_id, "person", {"title": note, "answer": answer.type})
        self._launch(run, Command(resume=[response]))

    async def resume(self, run_id: str) -> None:
        """Carry on from the last checkpoint. Agents that had finished are not run again."""
        run = await self._claim(run_id, ("stopped", "failed"), "This run is not stopped.", error="")
        await self._record(run_id, "resumed", {"title": "You continued the run"})
        state = await self._graph.aget_state(self._config(run))
        if state.next:
            self._launch(run, None)
            return
        # It stopped before the first step was saved.
        async with self.session() as s:
            profile = await s.get(Profile, run.profile_id)
        self._launch(run, self._question(run, profile))

    async def stop(self, run_id: str) -> None:
        task = self._tasks.get(run_id)
        if task is None:
            raise NotNow("This run is not working right now.")
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        async with self.session() as s:
            stopped = await s.execute(
                update(Run).where(Run.id == run_id, Run.status == "running").values(status="stopped")
            )
            if stopped.rowcount:
                s.add(Event(run_id=run_id, kind="stopped", data={"title": "You stopped the run"}))

    async def wait(self, run_id: str) -> None:
        """Until the run pauses or finishes. For tests."""
        if task := self._tasks.get(run_id):
            await task

    # ── Saved state ──────────────────────────────────────────────────────────

    async def checkpoints(self, run_id: str) -> list[dict]:
        """Every saved step, oldest first: which graph, what changed, and what was due to run next."""
        steps = []
        async for saved in self._checkpointer.alist({"configurable": {"thread_id": run_id}}):
            place, checkpoint = saved.config["configurable"], saved.checkpoint
            touched = checkpoint.get("updated_channels") or []
            changed = [c for c in touched if c in STATE_FIELDS]
            if not changed:  # the raw input, before the graph has taken it in
                continue
            due = [c.removeprefix("branch:to:") for c in touched if c.startswith("branch:to:")]
            due += [send.node for send in checkpoint["channel_values"].get("__pregel_tasks", [])]
            steps.append(
                {
                    "id": place["checkpoint_id"],
                    "namespace": place["checkpoint_ns"],
                    "subgraph": place["checkpoint_ns"].partition(":")[0],
                    "at": checkpoint["ts"],
                    "changed": sorted(changed),
                    "next": due,
                }
            )
        return steps[::-1]

    async def state(self, run_id: str, checkpoint_id: str, namespace: str) -> dict[str, Any]:
        """The whole state as it was saved at one checkpoint."""
        saved = await self._checkpointer.aget_tuple(
            {
                "configurable": {
                    "thread_id": run_id,
                    "checkpoint_ns": namespace,
                    "checkpoint_id": checkpoint_id,
                }
            }
        )
        values = saved.checkpoint["channel_values"] if saved else {}
        return {k: plain(v) for k, v in values.items() if k in STATE_FIELDS}

    # ── Internals ────────────────────────────────────────────────────────────

    def _config(self, run: Run) -> dict:
        return {"configurable": {"thread_id": run.id, "session_id": run.id, "user_id": run.profile_id}}

    def _question(self, run: Run, profile: Profile) -> dict:
        return {
            "user_id": profile.id,
            "session_id": run.id,
            "user_name": profile.name,
            "user_role": profile.role,
            "company_name": profile.company,
            "query": run.query,
            "client_brief": f"Notes from the user:\n{run.notes}" if run.notes else "",
        }

    async def _claim(self, run_id: str, allowed: tuple[str, ...], refusal: str, **values: Any) -> Run:
        """Move a run to `running`, unless someone else already has."""
        async with self.session() as s:
            claimed = await s.execute(
                update(Run)
                .where(Run.id == run_id, Run.status.in_(allowed))
                .values(status="running", **values)
            )
            if claimed.rowcount == 0:
                raise NotNow(refusal)
            return await s.get(Run, run_id)

    async def _finished_tasks(self, run_id: str) -> set[str]:
        async with self.session() as s:
            ends = await s.scalars(select(Event.data).where(Event.run_id == run_id, Event.kind == "end"))
            return {data["task"] for data in ends if "error" not in data}

    async def _record(self, run_id: str, kind: str, data: dict[str, Any]) -> None:
        async with self.session() as s:
            s.add(Event(run_id=run_id, kind=kind, data=data))

    def _launch(self, run: Run, graph_input: Any) -> None:
        task = asyncio.create_task(self._drive(run, graph_input))
        self._tasks[run.id] = task
        task.add_done_callback(lambda _: self._tasks.pop(run.id, None))

    async def _drive(self, run: Run, graph_input: Any) -> None:
        async def record(kind: str, data: dict[str, Any]) -> None:
            await self._record(run.id, kind, data)

        config = {**self._config(run), "callbacks": [CallWatcher(record)]}
        try:
            finished = await self._finished_tasks(run.id)
            async for namespace, mode, item in self._graph.astream(
                graph_input, config, stream_mode=["tasks", "custom"], subgraphs=True, durability="sync"
            ):
                if mode == "tasks":
                    # Continuing announces agents again whose saved answers are only being read back.
                    if item["id"] not in finished and (event := node_event(namespace, item)):
                        await record(*event)
                elif change := item.get("memory_update"):
                    await record("memory", change)
                    await self._keep_version(
                        run.profile_id, change["namespace"], change["after"], change["reason"], run.id
                    )
            state = await self._graph.aget_state(config)
            await self._rest(run, state)
        except Exception as exc:
            logger.exception("Run %s failed", run.id)
            message = f"{type(exc).__name__}: {exc}"[:500]
            async with self.session() as s:
                await s.execute(update(Run).where(Run.id == run.id).values(status="failed", error=message))
                s.add(
                    Event(run_id=run.id, kind="failed", data={"title": "The run failed", "detail": message})
                )

    async def _rest(self, run: Run, state: Any) -> None:
        """The graph has stopped by itself: at a gate, or at the end."""
        values, saved = state.values, state.values.get("report_metadata")
        async with self.session() as s:
            row = await s.get(Run, run.id)
            if state.interrupts:
                row.status = "awaiting_review"
                row.gate = gate_from(state.interrupts[0].value[0], values)
                kind, data = "gate", {"node": state.next[0], "gate": row.gate["kind"]}
            elif saved:
                await s.merge(
                    Report(
                        id=saved["id"],
                        run_id=run.id,
                        query=run.query,
                        title=saved["title"][:300],
                        summary=saved["executive_summary"],
                        content=values["final_report"],
                        tags=saved["topic_tags"],
                    )
                )
                row.status = "completed"
                kind, data = "saved", {"title": f"Report ready: {saved['title']}", "report": saved["id"]}
            else:
                row.status = "cancelled"
                kind, data = "ended", {"title": "The run ended without a report"}
            s.add(Event(run_id=run.id, kind=kind, data=data))
