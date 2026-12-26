"""
What a person sees at a gate and what they may answer, for the dashboard and the studio.

The graph speaks the Agent Inbox format. This turns its request into something a page can show, and a
page's answer back into a reply the graph understands.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StringConstraints

from strategic_analyst.reports.blocks import split_report
from strategic_analyst.schemas import DataSource

_KINDS = {
    "Review Research Plan": "plan",
    "Review Research Discoveries": "discoveries",
    "Review Final Report": "report",
}
_WHAT = {"plan": "the plan", "discoveries": "the findings", "report": "the report"}


class TaskEdit(BaseModel):
    task_id: str = ""
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
    data_sources: list[DataSource]
    priority: Literal["high", "medium", "low"] = "medium"


class SectionEdit(BaseModel):
    content: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=20_000)]


class Answer(BaseModel):
    """A person's reply at a gate."""

    type: Literal["accept", "respond", "edit", "ignore"]
    text: Annotated[str, StringConstraints(strip_whitespace=True, max_length=20_000)] = ""
    tasks: list[TaskEdit] | None = Field(default=None, min_length=1, max_length=10)
    sections: dict[str, SectionEdit] | None = None

    def resume(self, kind: str, name: str) -> tuple[dict, str]:
        """(reply for the graph, line for the timeline). Raises ValueError if it says nothing."""
        what, args = _WHAT[kind], self.text
        if self.type == "accept":
            note = f"{name} approved {what}"
        elif self.type == "ignore":
            note = f"{name} ended the run"
        elif self.type == "respond":
            if not self.text:
                raise ValueError("Write what should change.")
            note = f"{name} asked for changes to {what}: {self.text}"
        elif kind == "plan" and self.tasks:
            args = {"args": {"research_tasks": [t.model_dump() for t in self.tasks]}}
            note = f"{name} edited the questions"
        elif kind == "report" and self.sections:
            args = {"args": {"report_sections": {k: v.model_dump() for k, v in self.sections.items()}}}
            note = f"{name} edited the report"
        else:
            raise ValueError("There is nothing to change in that answer.")
        return {"type": self.type, "args": args}, note[:300]


def gate_from(request: dict, values: dict) -> dict[str, Any]:
    """The gate to store on a paused run, from the graph's interrupt and state."""
    kind = _KINDS[request["action_request"]["action"]]
    gate: dict[str, Any] = {"kind": kind, **request["action_request"]["args"]}
    if kind == "plan":
        gate["outline"] = values["plan_outline"]
    elif kind == "report":
        gate |= {"title": values["report_title"], "draft": values["report_draft"]}
    return gate


def show_gate(gate: dict | None) -> dict | None:
    """The stored gate as a page needs it: the draft report goes out as parsed blocks."""
    if not gate or gate["kind"] != "report":
        return gate
    shown = {k: v for k, v in gate.items() if k != "draft"}
    return {**shown, "blocks": split_report(gate["draft"])[1]}
