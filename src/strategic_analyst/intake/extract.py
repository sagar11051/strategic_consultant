"""Booking request → fields. Reads .eml, .pdf, and plain text."""

from __future__ import annotations

import io
from email import policy
from email.parser import BytesParser

from pypdf import PdfReader

from strategic_analyst.intake.rules import FIELD_NAMES, FIELDS
from strategic_analyst.llm import get_llm
from strategic_analyst.prompts import ORDER_EXTRACTION_PROMPT
from strategic_analyst.schemas import ExtractedOrder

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
    field_list = "\n".join(f"- {f.name}: {f.hint}" for f in FIELDS)
    result: ExtractedOrder = await (
        get_llm("utility", temperature=0.0)
        .with_structured_output(ExtractedOrder)
        .ainvoke(
            [
                {"role": "system", "content": ORDER_EXTRACTION_PROMPT.format(field_list=field_list)},
                {"role": "user", "content": text[:MAX_CHARS]},
            ]
        )
    )
    found = {f.name: {"value": f.value.strip(), "quote": f.quote.strip()} for f in result.fields}
    return {name: found.get(name, {"value": "", "quote": ""}) for name in FIELD_NAMES}
