from __future__ import annotations

from typing import Annotated, Literal

from langgraph.graph import MessagesState
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, create_model
from typing_extensions import TypedDict

from strategic_analyst.intake.rules import FIELDS

# ── Reducers ──────────────────────────────────────────────────────────────────

RESET = "__reset__"


def merge_dicts(a: dict, b: dict) -> dict:
    """Reducer: shallow-merge two dicts (b wins on key conflicts).

    Used for research_findings and report_sections so parallel Send() workers
    can each write their own key without overwriting each other.

    A merge can only add, so returning {} from a node clears nothing. To start
    over, include the RESET key: `{RESET: True, **new_values}`.
    """
    if b.get(RESET):
        return {k: v for k, v in b.items() if k != RESET}
    return {**a, **b}


DataSource = Literal["company_db", "web", "crm", "apps"]


# ── Main Agent State ──────────────────────────────────────────────────────────


class AgentState(MessagesState):
    """
    Full state for the strategic analyst agent.
    Extends MessagesState which provides built-in `messages` with
    reducer that appends new messages to existing ones.
    """

    # ── Session Identity ───────────────────────────────────────────────────────
    user_id: str
    session_id: str

    # ── User Identity (populated by context_loader from memory) ───────────────
    # These are cached here so every node can access them without parsing
    # memory_context. Updated whenever memory_writer detects profile changes.
    user_name: str  # e.g. "Arjun Mehta"
    user_role: str  # e.g. "Senior Strategy Consultant"
    company_name: str  # e.g. "Nexus Strategy Partners"

    # ── Current Request ────────────────────────────────────────────────────────
    query: str  # user's current request
    client_brief: str  # CRM record, contacts, commitments, recent notes
    session_notes: str  # answers to earlier questions in this session

    # ── Context Retrieval ──────────────────────────────────────────────────────
    retrieved_context: list[dict]  # RAG chunks: [{content, metadata, score}]
    memory_context: dict  # loaded memory: {namespace: content}

    # ── Planning ───────────────────────────────────────────────────────────────
    research_plan: str  # plan as markdown, for prompts and Agent Inbox
    plan_outline: dict  # the same plan as fields, without its tasks
    plan_approved: bool

    # ── Research ───────────────────────────────────────────────────────────────
    research_tasks: list[dict]  # [{task_id, question, context}]
    # Annotated with merge_dicts so parallel Send() task agents each write their
    # own key without overwriting other agents' findings.
    research_findings: Annotated[dict, merge_dicts]  # {task_id: {answer, sources, confidence}}
    follow_up: str  # extra direction from a gate, not yet turned into tasks
    supervisor_summary: str  # supervisor's synthesis of all findings
    discoveries: dict  # full SupervisorDiscoveries, shown at gate 2
    sources: list[str]  # numbered: sources[0] is cited as [1]

    # ── Report Writing ─────────────────────────────────────────────────────────
    # Annotated with merge_dicts so parallel Send() writer agents each write
    # their own section_id key without overwriting other sections.
    report_title: str
    report_brief: dict  # what every section must agree on: {answer, figures}
    report_sections: Annotated[dict, merge_dicts]  # {section_id: {title, content, instructions, order}}
    report_draft: str  # assembled full draft
    final_report: str  # approved final version
    report_format: Literal["markdown", "json", "pdf"]
    report_metadata: dict  # ReportMetadata plus id, set once saved

    # ── Routing / Control Flow ─────────────────────────────────────────────────
    current_phase: Literal["init", "planning", "research", "discoveries", "reporting", "final", "end"]
    hitl_response_type: str  # last HITL response type for routing
    supervisor_retry_count: int  # tracks re-research loops


# ── Input Schema ──────────────────────────────────────────────────────────────


class AgentInput(TypedDict):
    """What the graph caller passes in to start a session."""

    user_id: str
    query: str
    session_id: str | None  # auto-generated if not provided
    # Optional identity hints — context_loader falls back to memory if absent
    user_name: str | None
    user_role: str | None
    company_name: str | None
    client_brief: str | None  # what the workspace knows about the client in question


# ── Sub-agent State (used as Send() payload — not graph state) ─────────────────


class TaskAgentState(TypedDict):
    """State passed to each research task agent via Send()."""

    task_id: str
    question: str
    data_sources: list  # which DataSource values this agent may use
    context: str  # relevant context snippet for this task
    retry_count: int
    supervisor_critique: str  # empty on first attempt; supervisor feedback on retry
    user_id: str
    messages: Annotated[list, add_messages]


class WriterAgentState(TypedDict):
    """State passed to each report writer agent via Send()."""

    section_id: str
    section_title: str
    section_instructions: str  # what this section must cover
    order: int  # position in the report
    sources: list  # numbered list the section may cite from
    findings: str  # every finding with its evidence
    brief: dict  # report_brief: the answer, figures, and section titles all writers share
    previous_draft: str  # empty on the first attempt
    user_preferences: str  # from memory
    user_profile: str  # from memory
    supervisor_critique: str
    user_id: str
    messages: Annotated[list, add_messages]


# ── Structured Output — Research Plan ─────────────────────────────────────────


class ResearchTask(BaseModel):
    """A single research sub-task within the overall plan."""

    task_id: str = Field(description="Unique identifier, e.g. 'task_1'")
    question: str = Field(
        description="One specific question that stands on its own. The person answering it sees no other task "
        "and no other answer, so it never says 'the selected client' or 'based on task 1'."
    )
    data_sources: list[DataSource] = Field(
        description="Which sources this task may use. The agent gets no tools for the others."
    )
    priority: Literal["high", "medium", "low"] = Field(default="medium")


class ResearchPlan(BaseModel):
    """Structured research plan produced by the planner agent."""

    title: str = Field(description="Short title for this research engagement")
    objective: str = Field(description="What we are trying to discover or answer")
    background: str = Field(description="Context and why this research matters")
    question_limit: int = Field(
        default=5,
        description="How many questions this plan may have: the number in the user's preferences or latest "
        "feedback if there is one, otherwise 5",
    )
    tasks: list[ResearchTask] = Field(
        description="No more than question_limit, most important first. All are researched at the same time"
    )
    expected_deliverable: str = Field(description="What the final report should contain")
    frameworks: list[str] = Field(
        default_factory=list, description="Strategic frameworks to apply (SWOT, Porter's 5, etc.)"
    )


class FollowUpTasks(BaseModel):
    """Extra tasks created when a reviewer asks for more research."""

    tasks: list[ResearchTask] = Field(description="1-3 tasks that answer the reviewer's request")


# ── Structured Output — Task Agent Findings ───────────────────────────────────


class ResearchFinding(BaseModel):
    """What a single task agent returns to the supervisor."""

    task_id: str
    answer: str = Field(description="Direct answer to the research question")
    evidence: list[str] = Field(description="Key facts, data points, or quotes found")
    sources: list[str] = Field(description="URLs or document references")
    confidence: Literal["high", "medium", "low"]
    gaps: str = Field(default="", description="What could not be found or remains uncertain")


# ── Structured Output — Research Supervisor Review ────────────────────────────


class SupervisorReview(BaseModel):
    """Supervisor's evaluation of a task agent's finding."""

    task_id: str
    approved: bool
    critique: str = Field(default="", description="Specific feedback if not approved — what to look for")


class SupervisorDiscoveries(BaseModel):
    """Top-level synthesis from research supervisor to show user at HITL Gate 2."""

    summary: str = Field(description="2-3 paragraph synthesis of all findings")
    key_discoveries: list[str] = Field(description="Bulleted list of most important discoveries")
    open_questions: list[str] = Field(description="Questions that remain unanswered")
    intelligent_follow_ups: list[str] = Field(
        description="2-4 intelligent questions to ask user about the findings"
    )
    recommended_next_steps: list[str] = Field(description="What the supervisor recommends doing next")


# ── Structured Output — Memory Update ────────────────────────────────────────


class MemoryUpdate(BaseModel):
    """LLM-produced targeted memory update."""

    chain_of_thought: str = Field(description="What changed and why")
    updated_content: str = Field(description="The complete updated memory profile")


# ── Structured Output — Report Metadata ──────────────────────────────────────


class ReportMetadata(BaseModel):
    """Metadata for storing the report in Supabase."""

    title: str
    topic_tags: list[str]
    project_name: str
    executive_summary: str = Field(description="2-3 sentence summary for the database record")
    frameworks_used: list[str]


# ── Report Section Plan (used internally by report supervisor) ────────────────


class ReportSection(BaseModel):
    section_id: str
    title: str
    instructions: str = Field(description="What this section must cover, what data to use, tone")
    word_count_target: int = Field(default=200)


class WorkedFigure(BaseModel):
    """A calculation for the report. Code works out the result (subgraphs/report/figures.py)."""

    name: str = Field(default="", description="F1, F2, and so on, in order")
    label: str = Field(description="What it is, such as 'Weekly cost of the container'")
    expression: str = Field(
        description="Numbers, or names of earlier figures, with + - * / and brackets, no units: '24 * 118', 'F1 - 260'"
    )
    unit: str = Field(description="Unit of the result, such as EUR, cbm, or %")


class ReportStructure(BaseModel):
    """Planned structure of the report."""

    answer: str = Field(default="", description="The answer to the user's question, in 1-2 sentences")
    figures: list[WorkedFigure] = Field(
        default_factory=list, description="Every calculation needed, in order"
    )
    title: str = Field(description="Title for the reader: the question or its answer, under 90 characters")
    sections: list[ReportSection]
    formatting_notes: str = Field(description="Global formatting instructions based on user preferences")


# ── Structured Output — Workspace ─────────────────────────────────────────────


class ExtractedCommitment(BaseModel):
    """A promise found in notes from a call or an email thread."""

    statement: str = Field(description="What was promised, as a short imperative phrase")
    owner: Literal["us", "them"] = Field(description="'us' if our side promised it, 'them' if the client did")
    owner_name: str = Field(default="", description="The person who promised it, if the text names them")
    due_on: str = Field(default="", description="Due date as YYYY-MM-DD, or empty if none was given")
    quote: str = Field(description="The exact words in the text that contain the promise")


class ExtractedCommitments(BaseModel):
    commitments: list[ExtractedCommitment]


class AnswerPoint(BaseModel):
    text: str = Field(description="One fact, in one sentence")
    # Whole numbers, because asked for labels as text the model wrote a description of each record instead.
    records: list[int] = Field(description="The numbers of the records that state it: 3 for record R3")


class WorkspaceAnswer(BaseModel):
    """An answer from the workspace's own records."""

    answer: str = Field(description="The direct answer in one or two sentences, or empty if there is none")
    points: list[AnswerPoint] = Field(
        description="One to six separate facts behind it. Empty if there is none"
    )
    missing: str = Field(description="What the question asks that the records do not say, or empty")


class EmailDraft(BaseModel):
    subject: str = Field(description="Subject line, under 70 characters")
    body: str = Field(description="Plain-text email body, including greeting and sign-off")


class ExtractedField(BaseModel):
    quote: str = Field(description="The words that state it, copied exactly. Empty if the text does not.")
    value: str = Field(description="The same information in the requested form, or empty")


# One required entry per field. Given an open list instead, a small model sometimes returned none.
ExtractedOrder: type[BaseModel] = create_model(
    "ExtractedOrder",
    **{f.name: (ExtractedField, Field(description=f"{f.label}: {f.hint}")) for f in FIELDS},
)


class LinesToSoftware(BaseModel):
    lines: list[str] = Field(description="Each such line, copied exactly. Empty if there are none.")
