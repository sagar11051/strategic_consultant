"""
Offline stand-in for the chat model.

The graph, gates, tools, and database all run for real in demo mode. Only the model's replies are
scripted, from demo/content.py. It has the parts of the ChatOpenAI interface this project uses.
"""

from __future__ import annotations

import asyncio
import os
import re
import uuid
from datetime import date, datetime, timedelta
from typing import Any

from langchain_core.messages import AIMessage
from pydantic import BaseModel

from strategic_analyst.demo import answers, content


def _text(message: Any) -> str:
    return message["content"] if isinstance(message, dict) else message.content


def _scripted_finding(text: str) -> str:
    """Which finding answers this question."""
    question = text.lower()
    for key, needle in (
        ("low_week", "low-volume"),
        ("late", "late"),
        ("cost", "cost"),
        ("needs", "told us"),
        ("steady", "steady"),
    ):
        if needle in question:
            return key
    return "low_week"


class DemoChatModel:
    def __init__(
        self, role: str = "primary", schema: type[BaseModel] | None = None, tools: list | None = None
    ):
        self.role, self.schema, self.tools = role, schema, tools

    def with_structured_output(self, schema: type[BaseModel], **_: Any) -> DemoChatModel:
        return DemoChatModel(self.role, schema=schema)

    def bind_tools(self, tools: list, **_: Any) -> DemoChatModel:
        return DemoChatModel(self.role, tools=tools)

    async def ainvoke(self, messages: list, config: Any = None, **_: Any) -> Any:
        await asyncio.sleep(float(os.getenv("DEMO_PACE", "0.7")))
        system, last = _text(messages[0]), _text(messages[-1])
        if self.schema is not None:
            return self.schema.model_validate(getattr(self, f"_{self.schema.__name__}")(system, last))
        if self.tools is None:
            return AIMessage(
                f"Hello {content.USER_NAME.split()[0]}. Last time we looked at booking emails. "
                "Shall we look at Tidewell's service next?"
            )
        if "SECTION TO WRITE:" in system:
            title = re.search(r"SECTION TO WRITE: (.+)", system)[1]
            return AIMessage(dict(content.SECTIONS)[title])
        return self._research(messages, system)

    def _research(self, messages: list, system: str) -> AIMessage:
        question = re.search(r"RESEARCH QUESTION: (.+)", system)[1]
        if len(messages) <= 2:  # first turn: look something up
            names = {t.name for t in self.tools or []}
            call = (
                {"name": "client_lookup", "args": {"query": "Tidewell"}}
                if "client_lookup" in names
                else {"name": "hybrid_search", "args": {"query_text": question}}
            )
        else:
            weak = "why" in question.lower() and "SUPERVISOR CRITIQUE" not in system
            finding = content.WEAK_FINDING if weak else content.FINDINGS[_scripted_finding(question)]
            call = {"name": "Done", "args": {"summary": finding["answer"]}}
        return AIMessage("", tool_calls=[{**call, "id": uuid.uuid4().hex}])

    # ── Structured replies, one per schema ────────────────────────────────────

    def _ResearchPlan(self, system: str, last: str) -> dict:
        return content.PLAN

    def _FollowUpTasks(self, system: str, last: str) -> dict:
        return {"tasks": [content.FOLLOW_UP_TASK]}

    def _ResearchFinding(self, system: str, last: str) -> dict:
        task_id = re.search(r"exactly: (\S+)", system)[1]
        for finding in (content.WEAK_FINDING, *content.FINDINGS.values()):
            if f"[Analyst's answer]: {finding['answer']}" in last:
                return {"task_id": task_id, **finding}
        return {"task_id": task_id, **content.WEAK_FINDING}

    def _SupervisorReview(self, system: str, last: str) -> dict:
        weak = "Causes not established." in last
        return {"task_id": "", "approved": not weak, "critique": content.CRITIQUE if weak else ""}

    def _SupervisorDiscoveries(self, system: str, last: str) -> dict:
        return content.DISCOVERIES

    def _ReportStructure(self, system: str, last: str) -> dict:
        sections = [
            {"section_id": f"section_{i}", "title": title, "instructions": f"Cover: {title}"}
            for i, (title, _) in enumerate(content.SECTIONS, 1)
        ]
        return {"title": content.REPORT_TITLE, "sections": sections, "formatting_notes": "Short sections."}

    def _ReportMetadata(self, system: str, last: str) -> dict:
        return content.METADATA

    def _MemoryUpdate(self, system: str, last: str) -> dict:
        found = re.search(r"CURRENT MEMORY PROFILE \(([^)]*)\):\n(.*?)\n\nUPDATE REASON", system, re.S)
        profile, current = found[1], found[2]
        if profile == "company_profile" or last.startswith("User approved a report"):
            return {"chain_of_thought": "Nothing new to keep.", "updated_content": current}
        line = content.LEARNED_PROJECT if profile == "user_profile" else f"- {' '.join(last.split())[:240]}"
        updated = current if line in current else f"{current}\n{line}"
        return {"chain_of_thought": "Appended the new note.", "updated_content": updated}

    def _WorkspaceAnswer(self, system: str, last: str) -> dict:
        return answers.answer(last, system)

    def _EmailDraft(self, system: str, last: str) -> dict:
        contact = re.search(r"Contact: (\w+)", system)
        client = re.search(r"CLIENT: (.+)", system)
        if client and "Tidewell" in client[1]:
            subject = "A fixed weekly container from Ningbo"
            middle = (
                "On our last call you said a fixed arrival day matters more to you than price. We have looked at "
                "last quarter's shipments with that in mind.\n\n"
                "Eight of the 11 late deliveries missed the cut-off for a shared container. A container reserved for "
                "you each week would remove that cut-off. At your average volume it costs about the same as today.\n\n"
                "I would suggest an eight-week pilot with a minimum of 23 cbm a week."
            )
        else:
            subject = "How your bookings run today"
            middle = f"I would like to understand how {client[1] if client else 'your team'} books transport today."
        return {
            "subject": subject,
            "body": f"Hello {contact[1] if contact else '[name]'},\n\n{middle}\n\n"
            f"Could we take 20 minutes on [meeting date] to go through it?\n\nKind regards,\n{content.USER_NAME}\n"
            f"{content.COMPANY}",
        }

    def _ExtractedCommitments(self, system: str, last: str) -> dict:
        today = date.fromisoformat(re.search(r"Today is (\d{4}-\d{2}-\d{2})", system)[1])
        weekdays = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
        found = []
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", last):
            match = re.search(
                r"\b(we|i|they|he|she|[A-Z][a-z]+)(?:'ll| will)\s+(.+?)[.!?]?$", sentence.strip(), re.I
            )
            if not match:
                continue
            who, promise = match[1], match[2]
            due = ""
            if day := re.search(r"\bby ({})\b".format("|".join(weekdays)), promise, re.I):
                ahead = (weekdays.index(day[1].lower()) - today.weekday()) % 7 or 7
                due = (today + timedelta(days=ahead)).isoformat()
                promise = promise.replace(day[0], "").strip()
            ours = who.lower() in ("we", "i")
            found.append(
                {
                    "statement": promise[:1].upper() + promise[1:],
                    "owner": "us" if ours else "them",
                    "owner_name": "" if who.lower() in ("we", "i", "they", "he", "she") else who,
                    "due_on": due,
                    "quote": sentence.strip(),
                }
            )
        return {"commitments": found}

    def _ExtractedOrder(self, system: str, last: str) -> dict:
        patterns = {
            "customer": r"Customer: (.+)",
            "customer_ref": r"(?:Our ref|Reference|Ref): (\S+)",
            "pickup_location": r"Pickup: (.+?)(?: on |\n|$)",
            "pickup_date": r"Pickup: .+? on (\d{1,2} \w+ \d{4})",
            "delivery_location": r"Deliver to: (.+?)(?: by |\n|$)",
            "delivery_date": r"Deliver to: .+? by (\d{1,2} \w+ \d{4})",
            "goods": r"Goods: ([^,\n]+)",
            "packages": r"Goods: [^,\n]+, (.+)",
            "weight_kg": r"Gross weight: ([\d.,]+)",
            "container_no": r"Container: (\S+)",
            "incoterm": r"Terms: (\w{3})",
            "un_number": r"\bUN ?(\d{4})\b",
        }
        fields = {}
        for name, pattern in patterns.items():
            match = re.search(pattern, last)
            quote = match[1].strip() if match else ""
            value = quote
            if quote and name.endswith("_date"):
                try:
                    value = datetime.strptime(quote, "%d %B %Y").date().isoformat()
                except ValueError:
                    value = quote
            elif name == "weight_kg":
                value = quote.replace(",", "")
            fields[name] = {"value": value, "quote": quote}
        return fields

    def _LinesToSoftware(self, system: str, last: str) -> dict:
        return {"lines": re.findall(r"^(?:System|Assistant)[:,] .+", last, re.MULTILINE)}
