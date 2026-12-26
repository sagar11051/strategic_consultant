"""
What the studio keeps beside the graph's own checkpoints and memory: who, which runs, and what happened.

The event list is what the page draws from, live or replayed, so a finished run can be shown again.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, ForeignKey, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from strategic_analyst.workspace.models import UTCDateTime, new_id, now


class Base(DeclarativeBase):
    type_annotation_map = {datetime: UTCDateTime, dict[str, Any]: JSON, list[Any]: JSON}


class Profile(Base):
    """A person the agent works for. Long-term memory belongs to one of these."""

    __tablename__ = "profiles"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(200))
    role: Mapped[str] = mapped_column(String(200), default="")
    company: Mapped[str] = mapped_column(String(200), default="")
    created_at: Mapped[datetime] = mapped_column(default=now)


class Run(Base):
    """One session: a LangGraph thread. Follow-up questions stay in the same one."""

    __tablename__ = "runs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    profile_id: Mapped[str] = mapped_column(ForeignKey(Profile.id), index=True)
    query: Mapped[str] = mapped_column(Text)  # the newest question
    notes: Mapped[str] = mapped_column(Text, default="")
    # running | awaiting_review | stopped | failed | completed | cancelled
    status: Mapped[str] = mapped_column(String(20), default="running")
    gate: Mapped[dict[str, Any] | None]
    error: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(default=now)
    updated_at: Mapped[datetime] = mapped_column(default=now, onupdate=now)


class Event(Base):
    """
    One thing that happened. `kind` is one of:

    question, person, resumed     someone started, answered, or restarted the run
    start, end                    a node began or finished, with what it was given and returned
    model, tool                   a call made inside a node
    memory                        a long-term profile changed
    gate                          the graph stopped for a person
    saved, ended, stopped, failed how it came to rest
    """

    __tablename__ = "events"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey(Run.id), index=True)
    kind: Mapped[str] = mapped_column(String(20))
    data: Mapped[dict[str, Any]]
    at: Mapped[datetime] = mapped_column(default=now)


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey(Run.id), index=True)
    query: Mapped[str] = mapped_column(Text)
    title: Mapped[str] = mapped_column(String(300))
    summary: Mapped[str] = mapped_column(Text)
    content: Mapped[str] = mapped_column(Text)
    tags: Mapped[list[Any]]
    created_at: Mapped[datetime] = mapped_column(default=now)


class MemoryVersion(Base):
    """Every version of each long-term profile, so a change can be traced to a run and undone."""

    __tablename__ = "memory_versions"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    profile_id: Mapped[str] = mapped_column(ForeignKey(Profile.id), index=True)
    run_id: Mapped[str | None] = mapped_column(ForeignKey(Run.id))
    namespace: Mapped[str] = mapped_column(String(40))
    content: Mapped[str] = mapped_column(Text)
    reason: Mapped[str] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(default=now)
