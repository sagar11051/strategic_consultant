"""Email output. A draft becomes an .eml file for any mail app, or is sent over SMTP once approved."""

from __future__ import annotations

import asyncio
import smtplib
from email.message import EmailMessage
from email.utils import formatdate, make_msgid

from strategic_analyst.settings import get_settings


def build_message(*, sender: str, to: str, subject: str, body: str) -> EmailMessage:
    message = EmailMessage()  # rejects newlines in headers
    if sender:
        message["From"] = sender
    message["To"] = to
    message["Subject"] = subject
    message["Date"] = formatdate(localtime=True)
    message.set_content(body)
    return message


def as_eml(message: EmailMessage) -> bytes:
    message["X-Unsent"] = "1"  # mail apps open it as a draft to edit
    return message.as_bytes()


async def send(message: EmailMessage) -> None:
    settings = get_settings()
    message["Message-ID"] = make_msgid(domain=settings.smtp_from.rpartition("@")[2].strip("> ") or None)

    def deliver() -> None:
        if settings.smtp_port == 465:
            server: smtplib.SMTP = smtplib.SMTP_SSL(settings.smtp_host, 465, timeout=30)
        else:
            server = smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=30)
        with server:
            if settings.smtp_port != 465:
                server.starttls()
            if settings.smtp_user:
                server.login(settings.smtp_user, settings.smtp_password)
            server.send_message(message)

    await asyncio.to_thread(deliver)
