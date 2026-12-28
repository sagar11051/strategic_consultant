"""
Demo answers for the Ask page.

Simple rules stand in for the model. They read the same labelled records a live model would get, so an
answer changes when the records do, and a question the records cannot answer gets no answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime

NOT_FOUND = "None of the records in this workspace mention that."
_HEADING = re.compile(r"^\[R(\d+)\] (.+)$", re.M)
_SKIP = set(
    "what which when where does have with from about that this they them their your ours been were will would "
    "should could tell there client clients company latest much many".split()
)


@dataclass
class Row:
    number: int
    kind: str
    client: str
    title: str
    updated: str
    text: str
    flag: str

    def value(self, name: str) -> str:
        found = re.search(rf"{name}: (.+?)(?:\.(?:\s|$)|;|$)", self.text)
        return found[1] if found else ""

    @property
    def due(self) -> date | None:
        try:
            return datetime.strptime(self.value("Due"), "%d %B %Y").date()
        except ValueError:
            return None


def _rows(system: str) -> list[Row]:
    parts = _HEADING.split(system)
    rows = []
    for number, heading, body in zip(parts[1::3], parts[2::3], parts[3::3], strict=True):
        kind, *middle, updated = heading.split(" | ")
        text, _, flag = body.split("\n\nRULES:")[0].strip().partition("\nFlagged as a risk today: ")
        client = middle[0] if len(middle) == 2 else ""
        rows.append(
            Row(
                int(number),
                kind.split()[0],
                client,
                middle[-1],
                updated,
                " ".join(text.split()),
                flag.strip(),
            )
        )
    return rows


def _day(when: date | None) -> str:
    return f"{when.day} {when:%B}" if when else "no date"


def _quoted(text: str) -> str:
    return f"“{text}”"


_NUMBERS = ("No", "One", "Two", "Three", "Four", "Five", "Six", "Several")


def _count(n: int, word: str) -> str:
    number = _NUMBERS[n] if n < 7 else str(n)
    return f"{number} {word}{'' if n == 1 else 's'}"


def _reply(answer: str, points: list[tuple[str, list[Row]]], missing: str = "") -> dict:
    listed = [{"text": text, "records": [r.number for r in rows]} for text, rows in points]
    return {"answer": answer, "points": listed, "missing": missing}


def answer(question: str, system: str) -> dict:
    asked = question.casefold()
    rows = _rows(system)
    today = date.fromisoformat(re.search(r"Today is \w+ (\d{4}-\d{2}-\d{2})", system)[1])
    name = next((r.title for r in rows if r.kind == "client" and r.title.split()[0].casefold() in asked), "")
    mine = [r for r in rows if not name or r.client == name]

    def about(*words: str) -> bool:
        return any(w in asked for w in words)

    if about("decid", "decision"):
        found = [r for r in mine if r.kind == "decision" and "No longer in force" not in r.text]
        if not name:
            topic = _topic(asked) - {"decide", "decided", "decision", "decisions"}
            found = [r for r in found if not topic or _shared(topic, r)]
        if found:
            whose = f" about {name}" if name else ""
            points = [
                (f"{r.title}. {r.text.partition('Reason: ')[2].partition(' Review on')[0]}", [r])
                for r in found
            ]
            return _reply(
                f"{_count(len(found), 'decision')}{whose} {'is' if len(found) == 1 else 'are'} in force.",
                points,
            )
    elif about("promis", "commit", " owe"):
        found = [r for r in mine if r.kind == "commitment" and "Status: open" in r.text]
        ours = sorted((r for r in found if r.text.startswith("We ")), key=lambda r: r.due or date.max)
        if ours:
            late = [r for r in ours if r.due and r.due < today]
            points = [
                (
                    f"{r.client or 'No client'}: {r.title[:1].lower()}{r.title[1:]}, "
                    f"{'due' if r not in late else 'was due'} {_day(r.due)}.",
                    [r],
                )
                for r in ours
            ]
            open_ = (
                f"{_count(len(ours), 'promise')} to clients {'is' if len(ours) == 1 else 'are'} still open"
            )
            state = "none is late" if not late else f"{_NUMBERS[min(len(late), 7)].lower()} is late"
            if len(late) > 1:
                state = state.replace(" is ", " are ")
            return _reply(f"{open_}, and {state}.", points)
    elif about("risk", "worr", "trouble", "slip"):
        found = [r for r in mine if r.flag and r.kind in ("project", "commitment", "order")]
        projects = sorted((r for r in found if r.kind == "project"), key=lambda r: r.due or date.max)
        if projects:
            points = []
            for p in projects:
                points.append((p.flag, [p]))
                points += [(r.flag, [r]) for r in found if r.client == p.client and r.kind != "project"]
            names = " and ".join(_quoted(p.title) for p in projects)
            return _reply(f"{names} {'is' if len(projects) == 1 else 'are'} at risk.", points)
        if found:
            return _reply("No project is flagged, but these records are.", [(r.flag, [r]) for r in found])
    elif about("held", "holding", "stuck", "waiting", "today") and about("booking", "order"):
        held = [r for r in mine if r.kind == "order" and "held for a person" in r.text]
        ready = [r for r in mine if r.kind == "order" and "waiting to be accepted" in r.text]
        if held or ready:
            points = [
                (f"{_quoted(r.title)}: {r.text.partition('Problems found: ')[2].split(' Fields: ')[0]}", [r])
                for r in held
            ]
            points += [
                (f"{_quoted(r.title)} passed every check and waits to be accepted.", [r]) for r in ready
            ]
            return _reply(
                f"{_count(len(held), 'order')} {'is' if len(held) == 1 else 'are'} held until a person corrects "
                f"{'it' if len(held) == 1 else 'them'}."
                if held
                else "No order is held.",
                points,
            )
    elif name and about("latest", "happen", "news", "going on", "status"):
        notes = sorted((r for r in mine if r.kind == "note"), key=lambda r: r.updated, reverse=True)[:3]
        client = [r for r in mine if r.kind == "client"]
        if notes:
            stamp = date.fromisoformat(notes[0].updated.removeprefix("updated "))
            points = [
                (f"{_day(date.fromisoformat(r.updated.removeprefix('updated ')))}: {r.text}", [r])
                for r in notes
            ]
            points += [
                (f"Next step: {r.value('Next step').rstrip('.')}.", [r])
                for r in client
                if r.value("Next step")
            ]
            return _reply(f"The last note about {name} is from {_day(stamp)}.", points)

    return _closest(asked, mine)


def _topic(asked: str) -> set[str]:
    return set(re.findall(r"[a-z0-9-]{4,}", asked)) - _SKIP


def _shared(words: set[str], row: Row) -> int:
    text = f"{row.title} {row.text}".casefold()
    return sum(w.rstrip("s") in text for w in words)


def _closest(asked: str, rows: list[Row]) -> dict:
    """No rule fits: list the records that share the most words with the question, if any really do."""
    words = _topic(asked)
    scored = [(_shared(words, r), r) for r in rows]
    scored = [(n, r) for n, r in scored if n >= 2 or (n and n == len(words))]
    most = max((n for n, _ in scored), default=0)
    best = [r for n, r in sorted(scored, key=lambda x: (-x[0], x[1].kind != "document")) if n >= most - 1][:3]
    if not best:
        return _reply("", [], NOT_FOUND)
    points = [(f"{r.title}: {r.text[:260].rsplit('. ', 1)[0].rstrip('.')}.", [r]) for r in best]
    return _reply(f"{_count(len(best), 'record')} {'covers' if len(best) == 1 else 'cover'} this.", points)
