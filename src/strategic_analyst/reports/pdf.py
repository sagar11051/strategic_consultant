"""Typeset a report as a PDF with Typst. Runs in-process, with bundled fonts and no system libraries."""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import typst

from strategic_analyst.reports.blocks import split_report

_HERE = Path(__file__).parent


def attachment(title: str, suffix: str) -> dict[str, str]:
    """Headers that download a report under a safe version of its title."""
    stem = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:80] or "report"
    return {"Content-Disposition": f'attachment; filename="{stem}.{suffix}"'}


def render_pdf(
    markdown: str,
    *,
    title: str,
    summary: str = "",
    client: str = "",
    company: str = "",
    author: str = "",
    created: date,
    notice: str = "",
) -> bytes:
    data = {
        "title": title or split_report(markdown)[0] or "Report",
        "summary": summary,
        "client": client,
        "company": company,
        "author": author,
        "date": f"{created.day} {created:%B %Y}",
        "notice": notice,
        "blocks": split_report(markdown)[1],
    }
    return typst.compile(
        str(_HERE / "template.typ"),
        root=str(_HERE),
        font_paths=[str(_HERE / "fonts")],
        ignore_system_fonts=True,
        format="pdf",
        # Report text goes in as JSON, so nothing in it is ever read as Typst code.
        sys_inputs={"report": json.dumps(data)},
    )
