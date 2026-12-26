"""
The graph as people see it: every node, in the order the work flows, with a plain name.

`tests/test_studio.py` compares this with the compiled graph, so a node cannot be added or renamed there
and forgotten here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class Node:
    name: str  # as registered in the graph
    label: str
    does: str
    kind: Literal["step", "team", "gate"] = "step"  # team: several run at once, started through Send()


@dataclass(frozen=True)
class Lane:
    title: str
    nodes: tuple[Node, ...]
    subgraph: str = ""


LANES = (
    Lane(
        "Plan",
        (
            Node("context_loader", "Load memory", "Reads the four memory profiles and searches documents."),
            Node("greeting_node", "Open the session", "Picks up from what memory knows."),
            Node("planner_agent", "Planner", "Splits the question into up to five research questions."),
            Node("hitl_plan_gate", "You check the plan", "Nothing is researched until you agree.", "gate"),
        ),
    ),
    Lane(
        "Research",
        (
            Node("research_supervisor", "Supervisor", "Starts one agent for each question."),
            Node("task_agent", "Research agents", "Each answers one question, with its own tools.", "team"),
            Node("supervisor_review", "Review answers", "Sends weak answers back with a reason."),
            Node("discovery_synthesiser", "Summarise", "Turns the answers into findings."),
            Node("hitl_discovery_gate", "You check the findings", "Approve, or ask for more.", "gate"),
        ),
        "research_subgraph",
    ),
    Lane(
        "Report",
        (
            Node("report_supervisor", "Report lead", "Settles the answer, the sums, and the sections."),
            Node("writer_agent", "Writers", "Each drafts one section.", "team"),
            Node("section_reviewer", "Check claims", "Compares every claim with the findings."),
            Node("report_assembler", "Assemble", "Puts the sections together. No model."),
            Node("hitl_final_gate", "You check the report", "Approve, edit, or send it back.", "gate"),
        ),
        "report_subgraph",
    ),
    Lane(
        "Keep",
        (
            Node("save_report_node", "Save the report", "Writes the title, summary, and tags."),
            Node("memory_writer", "Update memory", "Notes what should outlive this session."),
        ),
    ),
)

# Ways back within a lane, from → to. The last gate can also return to an earlier lane.
LOOPS = (
    ("hitl_plan_gate", "planner_agent"),
    ("supervisor_review", "task_agent"),
    ("hitl_discovery_gate", "research_supervisor"),
    ("section_reviewer", "writer_agent"),
)


def as_json() -> dict[str, Any]:
    return {"lanes": [asdict(lane) for lane in LANES], "loops": LOOPS}
