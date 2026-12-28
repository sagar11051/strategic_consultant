"""Turns the name of a research source into something a person can open."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from strategic_analyst.settings import get_settings
from strategic_analyst.workspace.models import Client, Report

_CLIENT = "Client record: "


async def source_links(s: AsyncSession, workspace_id: str, names: list[str]) -> list[dict[str, Any]]:
    """
    {name, kind, href, updated_at} for each name, in the same order.

    `href` is empty when there is nothing to open, for example a file that lives outside this workspace.
    """
    clients = {
        c.name.casefold(): c
        for c in await s.scalars(select(Client).where(Client.workspace_id == workspace_id))
    }
    reports = {
        r.title.casefold(): r
        for r in await s.scalars(select(Report).where(Report.workspace_id == workspace_id))
    }
    documents: dict[str, dict] = {}
    if get_settings().demo:
        from strategic_analyst.demo.search import documents as demo_documents

        documents = {d["title"].casefold(): d for d in demo_documents()}

    def resolve(name: str) -> dict[str, Any]:
        plain = name.strip().casefold()
        if plain.startswith(("https://", "http://")):
            return {"kind": "Web page", "href": name.strip(), "updated_at": None}
        if name.startswith(_CLIENT):
            if client := clients.get(plain.removeprefix(_CLIENT.casefold())):
                return {
                    "kind": "Client record",
                    "href": f"/clients/{client.id}",
                    "updated_at": client.updated_at,
                }
            return {"kind": "Client record", "href": "", "updated_at": None}
        # Agents may add a page number after the title.
        for title, document in documents.items():
            if plain.startswith(title):
                return {
                    "kind": "Sample document",
                    "href": f"/documents/{document['slug']}",
                    "updated_at": document["updated_at"],
                }
        if report := reports.get(plain):
            return {"kind": "Report", "href": f"/reports/{report.id}", "updated_at": report.created_at}
        if plain == "your notes":
            return {"kind": "What you wrote in the question", "href": "", "updated_at": None}
        return {"kind": "Document", "href": "", "updated_at": None}

    return [{"name": name, **resolve(name)} for name in names]
