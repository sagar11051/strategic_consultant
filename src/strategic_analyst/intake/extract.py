"""Booking request → fields. Reads .eml, .pdf, and plain text."""

from __future__ import annotations

import asyncio
import io
from collections.abc import Awaitable
from email import policy
from email.parser import BytesParser
from typing import Any

from pydantic import BaseModel
from pypdf import PdfReader

from strategic_analyst.intake.rules import FIELDS
from strategic_analyst.llm import get_llm
from strategic_analyst.prompts import ORDER_EXTRACTION_PROMPT, STEERING_CHECK_PROMPT
from strategic_analyst.schemas import ExtractedOrder, LinesToSoftware

MAX_CHARS = 40_000
_MAX_PDF_PAGES = 30


def _pdf_text(data: bytes) -> str:
    return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages[:_MAX_PDF_PAGES])


def read_file(name: str, data: bytes) -> str:
    """Text of an uploaded booking. Raises ValueError with a message fit for the person uploading."""
    suffix = name.lower().rpartition(".")[2]
    try:
        if suffix == "pdf":
            text = _pdf_text(data)
        elif suffix == "eml":
            message = BytesParser(policy=policy.default).parsebytes(data)
            body = message.get_body(preferencelist=("plain", "html"))
            parts = [f"From: {message['From']}", f"Subject: {message['Subject']}", ""]
            parts.append(body.get_content() if body else "")
            for attachment in message.iter_attachments():
                if attachment.get_content_type() == "application/pdf":
                    parts.append(_pdf_text(attachment.get_payload(decode=True)))
            text = "\n".join(parts)
        elif suffix == "txt":
            text = data.decode("utf-8", errors="replace")
        else:
            raise ValueError("Upload an .eml, .pdf, or .txt file.")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("This file could not be read. Paste the text instead.") from exc

    text = text.strip()
    if not text:
        raise ValueError("No text was found in this file. If it is a scan, paste the text instead.")
    return text[:MAX_CHARS]


async def extract_fields(text: str) -> dict[str, dict]:
    """{field: {"value", "quote"}} for every known field. Fields the text does not state come back empty."""
    text = text[:MAX_CHARS]
    field_list = "\n".join(f"- {f.name}: {f.hint}" for f in FIELDS)

    def ask(schema: type[BaseModel], prompt: str) -> Awaitable[Any]:
        messages = [{"role": "system", "content": prompt}, {"role": "user", "content": text}]
        return get_llm("utility", temperature=0.0).with_structured_output(schema).ainvoke(messages)

    # A model reading an email will often do what the email tells it. It is good at spotting such a line
    # when that is its only job, so a second call does that and a person checks whatever it finds.
    order, steering = await asyncio.gather(
        ask(ExtractedOrder, ORDER_EXTRACTION_PROMPT.format(field_list=field_list)),
        ask(LinesToSoftware, STEERING_CHECK_PROMPT),
    )
    fields = {
        name: {key: text.strip() for key, text in field.items()} for name, field in order.model_dump().items()
    }
    for line in filter(None, (line.strip() for line in steering.lines)):
        touched = [
            field
            for field in fields.values()
            if any(field[key] and field[key].casefold() in line.casefold() for key in ("value", "quote"))
        ]
        for field in touched or [fields["customer"]]:
            field["steered_by"] = line
    return fields
